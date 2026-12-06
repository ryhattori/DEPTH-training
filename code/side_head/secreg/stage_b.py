"""Stage B: refinement given the section AND the atlas rendered at a current placement.

Input channels (canvas, 512 x 512 at 25 um/px): the section image; the atlas Nissl sampled at the current placement's
coordinates for every canvas pixel; and those coordinates themselves (3 channels, CCF um normalised). The network
(CoordNet with in_chans=5) predicts the true CCF coordinate of every cell, like Stage A; its plane fit is the refined
anchoring, and its dense map minus that plane is the in-plane (nonlinear) displacement.

Training: the current placement is the truth's own affine fit, perturbed the way Stage A errs (shift, in-plane turn,
scale, depth, tilts, smooth warp; sometimes far off), so the network learns to pull a placement back to the truth.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

from . import samples as SM
from .model import CCF_OFFSET, CCF_SCALE

N_IN = 5
MODE = "nissl"          # atlas channel: "nissl" (texture; b1) or "anatomy" (region edges + division map; b2)


def n_in(mode):
    return 5 if mode == "nissl" else 6


def fit_affine_t(co, valid):
    """Least-squares affine per sample: canvas px [x, y, 1] -> CCF um. co (B, 3, h, w), valid (B, h, w) -> (B, 3, 3)."""
    B, _, h, w = co.shape
    dev = co.device
    c = (torch.arange(h, device=dev, dtype=torch.float32) + 0.5) * SM.STRIDE
    ys, xs = torch.meshgrid(c, c, indexing="ij")
    X = torch.stack([xs, ys, torch.ones_like(xs)], -1).reshape(1, -1, 3).expand(B, -1, -1)
    v = valid.reshape(B, -1, 1).float()
    Y = co.reshape(B, 3, -1).transpose(1, 2)
    XtX = (X * v).transpose(1, 2) @ X + 1e-3 * torch.eye(3, device=dev)
    XtY = (X * v).transpose(1, 2) @ Y
    return torch.linalg.solve(XtX, XtY)


def _rot(axis, ang):
    """Rotation matrices (B, 3, 3) about unit axes (B, 3) by angles (B,) - Rodrigues."""
    K = torch.zeros(axis.shape[0], 3, 3, device=axis.device)
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 2] = -axis[:, 2], axis[:, 1], -axis[:, 0]
    K = K - K.transpose(1, 2)
    s, c = torch.sin(ang)[:, None, None], torch.cos(ang)[:, None, None]
    return torch.eye(3, device=axis.device) + s * K + (1 - c) * (K @ K)


def perturb(A, centre_px, gen, far_p=0.15, scale_sd=0.04):
    """A (B, 3, 3) canvas -> CCF; centre_px (B, 2) the tissue centre. Returns the perturbed affine and a smooth
    in-plane warp (B, 512, 512, 3) to add to its coordinates."""
    B, dev = A.shape[0], A.device
    r = lambda *s: torch.rand(*s, generator=gen, device=dev)                           # noqa: E731
    nrm = lambda *s: torch.randn(*s, generator=gen, device=dev)                       # noqa: E731
    e1 = F.normalize(A[:, 0], dim=1)
    e2 = F.normalize(A[:, 1] - (A[:, 1] * e1).sum(1, keepdim=True) * e1, dim=1)
    n = torch.cross(e1, e2, dim=1)
    far = r(B) < far_p
    theta = torch.where(far, (r(B) * 2 - 1) * math.radians(45), nrm(B) * math.radians(3))
    shift = torch.where(far[:, None], (r(B, 2) * 2 - 1) * 1500.0, nrm(B, 2) * 150.0)
    depth = torch.where(r(B) < 0.1, (r(B) * 2 - 1) * 600.0, nrm(B) * 150.0)
    t1, t2 = nrm(B) * math.radians(3), nrm(B) * math.radians(3)
    s = torch.exp(nrm(B) * scale_sd)
    R = _rot(e1, t1) @ _rot(e2, t2) @ _rot(n, theta)
    c = torch.cat([centre_px, torch.ones(B, 1, device=dev)], 1)[:, None] @ A           # (B, 1, 3) centre in CCF
    L = s[:, None, None] * (A[:, :2] @ R.transpose(1, 2))                                # new linear rows
    off = c[:, 0] + shift[:, :1] * e1 + shift[:, 1:] * e2 + depth[:, None] * n
    off = off - (centre_px[:, :1] * L[:, 0] + centre_px[:, 1:] * L[:, 1])
    Ap = torch.cat([L, off[:, None]], 1)
    amp = r(B) ** 1.5 * 100.0                                                             # smooth warp, um
    g = nrm(B, 2, 4, 4)
    g = F.interpolate(g, size=(SM.SIZE, SM.SIZE), mode="bicubic", align_corners=True) * amp[:, None, None, None]
    warp = g[:, 0, :, :, None] * e1[:, None, None] + g[:, 1, :, :, None] * e2[:, None, None]
    return Ap, warp


def pixel_coords(A, warp=None):
    """CCF um (B, H, W, 3) of every canvas pixel under affine A (B, 3, 3) (+ an optional warp)."""
    dev = A.device
    c = torch.arange(SM.SIZE, device=dev, dtype=torch.float32) + 0.5
    ys, xs = torch.meshgrid(c, c, indexing="ij")
    X = torch.stack([xs, ys, torch.ones_like(xs)], -1)                                  # (H, W, 3)
    C = torch.einsum("hwk,bkj->bhwj", X, A)
    return C if warp is None else C + warp


def render(atlas, C):
    """Atlas Nissl at CCF um C (B, H, W, 3) -> (B, H, W); 0 outside the volume."""
    size = torch.tensor(atlas.shape[::-1].copy(), device=C.device, dtype=C.dtype)
    g = (C / atlas.res).flip(-1) / size * 2 - 1
    vol = atlas.nissl.expand(C.shape[0], -1, -1, -1, -1)
    return F.grid_sample(vol, g[:, None], mode="bilinear", padding_mode="zeros", align_corners=False)[:, 0, 0]


def render_labels(atlas, C):
    """Compact atlas label (nearest) at CCF um C (B, H, W, 3) -> (B, H, W) long; 0 outside."""
    size = torch.tensor(atlas.shape[::-1].copy(), device=C.device, dtype=C.dtype)
    g = (C / atlas.res).flip(-1) / size * 2 - 1
    vol = atlas.labels.expand(C.shape[0], -1, -1, -1, -1)
    return F.grid_sample(vol, g[:, None], mode="nearest", padding_mode="zeros", align_corners=False)[:, 0, 0].long()


def make_inputs(x_img, C, atlas, mode=None):
    """x_img (B, 1, H, W) as Stage A gets it; C (B, H, W, 3) current placement -> (B, n_in(mode), H, W).
    "nissl": the atlas Nissl texture. "anatomy": region boundaries + the major division of every pixel (no texture,
    so the network must match structure, which carries over to any stain)."""
    mode = mode or MODE
    off = torch.tensor(CCF_OFFSET, device=C.device).view(1, 3, 1, 1)
    coords = (C.permute(0, 3, 1, 2) - off) / CCF_SCALE
    if mode == "nissl":
        nis = render(atlas, C)[:, None]
        return torch.cat([x_img, (nis.clamp(0, 1.5) - 0.3) / 0.3, coords], 1)
    lab = render_labels(atlas, C).clamp(0, len(atlas.label_ids) - 1)
    edge = ((lab != torch.roll(lab, 1, 1)) | (lab != torch.roll(lab, 1, 2))).float()[:, None]
    edge = F.max_pool2d(edge, 3, 1, 1)                                                   # ~2 px wide lines
    grp = atlas.group_of_label[lab].float()
    grp = torch.where(lab > 0, grp + 1, torch.zeros_like(grp))[:, None]                   # 0 = outside the brain
    return torch.cat([x_img, edge * 2 - 1, grp / 7.0 - 1, coords], 1)


def stem_from_stage_a(sd_a: dict, sd_b: dict, n_in_b: int | None = None) -> dict:
    """Stage B weights from Stage A's: the image channel of the first conv copied, the new channels zero (so Stage B
    starts as Stage A and learns to use the atlas), everything else copied."""
    out = dict(sd_b)
    for k, v in sd_a.items():
        if k in out and out[k].shape == v.shape:
            out[k] = v
        elif k in out and v.dim() == 4 and out[k].shape[1] == (n_in_b or N_IN) and v.shape[1] == 1:
            w = torch.zeros_like(out[k])
            w[:, :1] = v
            out[k] = w
    return out


# ------------------------------------------------------------------------------------------- pieces

def piece_labels(valid_np, min_frac=0.03):
    """Connected pieces of a section's labelled cells (h, w) -> label map (0 = none) and the labels kept."""
    from scipy import ndimage as ndi
    lab, n = ndi.label(ndi.binary_opening(valid_np))
    if n == 0:
        return np.zeros_like(valid_np, np.int32), []
    sizes = np.bincount(lab.ravel())[1:]
    keep = [i + 1 for i in range(n) if sizes[i] >= min_frac * valid_np.sum()]
    return lab.astype(np.int32), keep


def fill_nearest(lab_cells):
    """Every cell takes the label of its nearest labelled cell; upsampled to canvas pixels (H, W)."""
    from scipy import ndimage as ndi
    if (lab_cells > 0).any():
        _, (iy, ix) = ndi.distance_transform_edt(lab_cells == 0, return_indices=True)
        lab_cells = lab_cells[iy, ix]
    return np.kron(lab_cells, np.ones((SM.STRIDE, SM.STRIDE), lab_cells.dtype))


def coords_from_pieces(fits, dev):
    """Per-piece placements [(A (3, 3) numpy canvas -> CCF, cell mask (h, w))] -> CCF um of every canvas pixel
    (1, H, W, 3): each pixel follows its nearest piece."""
    lab = np.zeros(fits[0][1].shape, np.int32)
    for k, (_, cm) in enumerate(fits):
        lab[cm & (lab == 0)] = k + 1
    full = torch.from_numpy(fill_nearest(lab)).to(dev)
    As = torch.tensor(np.stack([A for A, _ in fits]), device=dev, dtype=torch.float32)
    C = pixel_coords(As)                                                               # (P, H, W, 3)
    idx = (full.clamp(min=1) - 1).long()
    return torch.gather(C, 0, idx[None, ..., None].expand(1, -1, -1, 3))
