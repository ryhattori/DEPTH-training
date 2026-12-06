"""Allen section images -> training canvas shards (512 px at 25 um/px, stride-4 ground truth from the anchoring).

ISH images are made grey and inverted (tissue bright on dark, like fluorescence); connectivity (STP) images use
the red channel (background autofluorescence, not the green projection signal).

    python tools/prep_allen.py --allen F:/.../data/allen --out F:/.../data/allen_canvas
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from secreg import geometry as G  # noqa: E402
from secreg import samples as SM  # noqa: E402
from secreg.heldout import HELDOUT_SPECIMENS  # noqa: E402


def to_fluor_grey(rgb: np.ndarray, product: str) -> np.ndarray:
    """Tissue bright on a background of ~0. Connectivity: the blue channel - red and green are saturated in the
    API's default display range (tissue median ~250); blue holds the autofluorescence structure. ISH: inverted
    grey. Each image's own background level is subtracted so it matches the canvas padding (no frame edge)."""
    if product == "conn":
        g = rgb[..., 2].astype(np.float32)
    else:
        g = 255.0 - rgb.astype(np.float32).mean(-1)
    m = tissue_mask(g)
    bg = np.median(g[~m]) if (~m).any() else 0.0
    return np.clip(g - bg, 0, None)


def tissue_mask_otsu(g: np.ndarray) -> np.ndarray:
    """Otsu on raw intensity (v0; keeps only the bright parts of 4x DAPI and of faint ISH - superseded)."""
    from scipy import ndimage as ndi
    from skimage.filters import threshold_otsu
    s = ndi.gaussian_filter(g, 1.5)
    m = s > threshold_otsu(s)
    m = ndi.binary_opening(m, iterations=1)
    return ndi.binary_fill_holes(m)


def tissue_mask_log(g: np.ndarray) -> np.ndarray:
    """Otsu on log intensity: separates background (~0) from ALL tissue, also dim deep tissue next to a bright rim
    (4x widefield DAPI), where Otsu on raw intensity keeps only the bright parts."""
    from scipy import ndimage as ndi
    from skimage.filters import threshold_otsu
    s = ndi.gaussian_filter(g.astype(np.float64), 1.5)
    pos = s[s > 0]
    if pos.size < 10:
        return tissue_mask_otsu(g)
    lg = np.log1p(s / (np.percentile(pos, 50) * 0.05 + 1e-9))
    m = lg > threshold_otsu(lg)
    m = ndi.binary_opening(m, iterations=1)
    return ndi.binary_fill_holes(m)


def tissue_mask(g: np.ndarray) -> np.ndarray:
    """Default tissue mask (from 2026-10-10): Otsu on log intensity."""
    return tissue_mask_log(g)


def to_canvas(img: np.ndarray, px_um: float, anchoring, mask_fn=None):
    """Resample an image (any px size) onto the canvas, tissue centred. Returns canvas image (float), mask,
    the canvas->image pixel affine (2x3) and the per-cell coords / tissue fraction."""
    h, w = img.shape
    f = px_um / SM.PX_UM                                    # image px -> canvas px
    small = cv2.resize(img, (max(1, round(w * f)), max(1, round(h * f))), interpolation=cv2.INTER_AREA)
    m0 = (mask_fn or tissue_mask)(small)
    ys, xs = np.nonzero(m0)
    cy, cx = (ys.mean(), xs.mean()) if len(xs) else (small.shape[0] / 2, small.shape[1] / 2)
    sx, sy = small.shape[1] / w, small.shape[0] / h
    # canvas pixel X -> small pixel X - off, off chosen so the tissue centre lands at the canvas centre
    ox, oy = SM.SIZE / 2 - cx, SM.SIZE / 2 - cy
    m_aff = np.float32([[1, 0, ox], [0, 1, oy]])
    canvas = cv2.warpAffine(small, m_aff, (SM.SIZE, SM.SIZE), flags=cv2.INTER_LINEAR, borderValue=0)
    mask = cv2.warpAffine(m0.astype(np.uint8), m_aff, (SM.SIZE, SM.SIZE), flags=cv2.INTER_NEAREST) > 0
    # canvas px (X, Y) -> original image px: ((X - ox) / sx, (Y - oy) / sy)
    cen = SM.cell_centres().reshape(-1, 2)
    img_xy = np.column_stack([(cen[:, 0] - ox) / sx, (cen[:, 1] - oy) / sy])
    ccf = G.qn_to_ccf(G.anchoring_points(anchoring, w, h, img_xy))
    n = SM.SIZE // SM.STRIDE
    frac = mask.reshape(n, SM.STRIDE, n, SM.STRIDE).mean(axis=(1, 3))
    co = np.where((frac >= 0.25)[None], np.round(ccf.T.reshape(3, n, n)), SM.INVALID).astype(np.int16)
    to_img = np.float32([[1 / sx, 0, -ox / sx], [0, 1 / sy, -oy / sy]])
    return canvas, mask, to_img, co, np.round(frac * 255).astype(np.uint8)


ALLEN_DIR = None


def _one(r):
    rgb = np.asarray(Image.open(Path(ALLEN_DIR) / "images" / f"{r['section_image_id']}.jpg").convert("RGB"))
    g = to_fluor_grey(rgb, r["product"])
    px_um = r["resolution_um"] * r["width_full"] / r["width"]
    canvas, mask, _, co, ti = to_canvas(g, px_um, r["anchoring"])
    if mask.sum() < 1500 or (co[0] != SM.INVALID).sum() < 100:
        return None
    hi = np.percentile(canvas[mask], 99.5)
    img = np.clip(canvas / (hi + 1e-6), 0, 1)
    meta = {"kind": "allen", "product": r["product"], "section_image_id": r["section_image_id"],
            "data_set_id": r["data_set_id"], "specimen_id": r["specimen_id"], "anchoring": r["anchoring"],
            **G.plane_angles(r["anchoring"])}
    return r["split"], np.round(img * 255).astype(np.uint8), co, ti, meta


def _init(d):
    global ALLEN_DIR
    ALLEN_DIR = d


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--allen", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    from concurrent.futures import ProcessPoolExecutor
    recs = [json.loads(s) for s in (Path(a.allen) / "sections.jsonl").read_text().splitlines()]
    recs = [r for r in recs if r["specimen_id"] not in HELDOUT_SPECIMENS]
    writers = {}
    n_skip = 0
    _init(a.allen)
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(a.allen,)) as ex:   # order kept by map
        for k, res in enumerate(ex.map(_one, recs, chunksize=16)):
            if res is None:
                n_skip += 1
                continue
            sp, img, co, ti, meta = res
            if sp not in writers:
                writers[sp] = SM.ShardWriter(a.out, f"allen_{sp}", 1000)
            writers[sp].add(img, co, ti, meta)
            if (k + 1) % 1000 == 0:
                print(f"{k + 1}/{len(recs)}", flush=True)
    for w in writers.values():
        w.flush()
    print({sp: (w.k, "shards") for sp, w in writers.items()}, "skipped", n_skip, flush=True)


if __name__ == "__main__":
    main()
