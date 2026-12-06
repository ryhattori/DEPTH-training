"""Training samples on a common canvas: a 512 x 512 grey image at 25 um/px, and its ground truth at stride 4
(128 x 128 cells): CCF um of each cell (int16, INVALID outside tissue) and the tissue fraction of each cell.

Stored in shards (.npz): image uint8 (N, 512, 512), coords int16 (N, 3, 128, 128), tissue uint8 (N, 128, 128)
(0..255 = fraction), plus a JSON list of per-sample metadata.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

SIZE = 512
STRIDE = 4
PX_UM = 25.0
INVALID = -32768


def cells_from_pixels(coords_3hw: np.ndarray, mask_hw: np.ndarray, stride: int = STRIDE):
    """Per-pixel CCF coords (3, H, W; NaN outside) + mask -> per-cell mean coords (int16) and tissue fraction."""
    c, h, w = coords_3hw.shape
    m = mask_hw.reshape(h // stride, stride, w // stride, stride).astype(np.float32)
    frac = m.mean(axis=(1, 3))
    x = np.nan_to_num(coords_3hw, nan=0.0).reshape(c, h // stride, stride, w // stride, stride)
    s = (x * m[None]).sum(axis=(2, 4))
    n = m.sum(axis=(1, 3))
    mean = s / np.maximum(n, 1)[None]
    out = np.where((frac >= 0.25)[None], np.round(mean), INVALID).astype(np.int16)
    return out, np.round(frac * 255).astype(np.uint8)


def cell_centres(n_cells: int = SIZE // STRIDE, stride: int = STRIDE) -> np.ndarray:
    """Canvas pixel coordinates (x, y) of the cell centres, (n, n, 2)."""
    c = (np.arange(n_cells) + 0.5) * stride
    xs, ys = np.meshgrid(c, c)
    return np.stack([xs, ys], -1)


ML_MID_UM = 5700.0      # CCFv3 midline; the CCFv3 template is symmetric about it


def mirrored_cells(coords_i16: np.ndarray, win: int = 5) -> np.ndarray:
    """(N, 3, H, W) int16 targets -> (N, H, W) bool: the cell belongs to a mirrored (face-down) placement.

    Local handedness from the target map: with U = d(ccf)/dx and V = d(ccf)/dy, a face-up coronal placement
    (screen right = animal's left = +ML, screen down = +DV) has (U x V) pointing anterior (AP component < 0).
    The sign is averaged over a win x win neighbourhood; cells with no valid neighbourhood take their connected
    component's majority."""
    from scipy import ndimage as ndi
    co = coords_i16.astype(np.float32)
    valid = coords_i16[:, 0] != INVALID
    u = co[:, :, :, 1:] - co[:, :, :, :-1]                      # d/dx, (N, 3, H, W-1)
    v = co[:, :, 1:, :] - co[:, :, :-1, :]                      # d/dy, (N, 3, H-1, W)
    u, v = u[:, :, :-1, :], v[:, :, :, :-1]                     # both (N, 3, H-1, W-1) at cell (i, j)
    ok = valid[:, :-1, :-1] & valid[:, :-1, 1:] & valid[:, 1:, :-1]
    n_ap = u[:, 1] * v[:, 2] - u[:, 2] * v[:, 1]                # AP component of U x V ([AP, DV, ML] order)
    s = np.zeros(valid.shape, np.float32)
    c = np.zeros(valid.shape, np.float32)
    s[:, :-1, :-1] = np.where(ok, np.sign(n_ap), 0)
    c[:, :-1, :-1] = ok
    ss = ndi.uniform_filter(s, size=(1, win, win), mode="constant")
    cc = ndi.uniform_filter(c, size=(1, win, win), mode="constant")
    out = ss > 0
    undefined = valid & (cc < 0.5 / win ** 2)
    for i in np.nonzero(undefined.any(axis=(1, 2)))[0]:
        lab, n = ndi.label(valid[i], structure=np.ones((3, 3)))
        for k in range(1, n + 1):
            comp = lab == k
            fill = comp & undefined[i]
            if fill.any():
                out[i][fill] = s[i][comp].sum() > 0
    return out & valid


def canonical_face_up(coords_i16: np.ndarray, chunk: int = 500) -> np.ndarray:
    """Targets in the face-up convention (QuickNII / DeepSlice / the experts'): wherever a placement is mirrored,
    reflect ML across the midline. A nearly symmetric coronal section does not show which way up it lies, so the
    network is asked for the face-up reading; face-down detection is FathomScan's job. In place; returns it."""
    for i in range(0, len(coords_i16), chunk):
        part = coords_i16[i:i + chunk]
        m = mirrored_cells(part)
        ml = part[:, 2]
        ml[m] = np.round(2 * ML_MID_UM - ml[m].astype(np.float32)).astype(np.int16)
    return coords_i16


class ShardWriter:
    def __init__(self, out_dir, prefix: str, per_shard: int = 1000):
        self.dir = Path(out_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.prefix, self.per = prefix, per_shard
        self.buf, self.meta, self.k = [], [], 0

    def add(self, image_u8, coords_i16, tissue_u8, meta: dict):
        self.buf.append((image_u8, coords_i16, tissue_u8))
        self.meta.append(meta)
        if len(self.buf) >= self.per:
            self.flush()

    def flush(self):
        if not self.buf:
            return
        p = self.dir / f"{self.prefix}_{self.k:04d}"
        np.savez(str(p) + ".npz", image=np.stack([b[0] for b in self.buf]),
                 coords=np.stack([b[1] for b in self.buf]), tissue=np.stack([b[2] for b in self.buf]))
        Path(str(p) + ".json").write_text(json.dumps(self.meta, default=float))
        self.buf, self.meta = [], []
        self.k += 1


def load_shards(paths) -> dict:
    """Concatenate shards into memory: {'image', 'coords', 'tissue', 'meta'}."""
    ims, cos, tis, metas = [], [], [], []
    for p in paths:
        d = np.load(p)
        ims.append(d["image"])
        cos.append(d["coords"])
        tis.append(d["tissue"])
        metas += json.loads(Path(str(p)[:-4] + ".json").read_text())
    return {"image": np.concatenate(ims), "coords": np.concatenate(cos), "tissue": np.concatenate(tis),
            "meta": metas}
