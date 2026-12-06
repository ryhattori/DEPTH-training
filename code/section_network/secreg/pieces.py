"""What a piece of a section is, read off Stage A's coordinate map: which side of the brain (left / right / both),
which part (olfactory bulb / brain / both), and how complete it is (its area over the brain's cross-section on its
plane). For FathomScan's reassembly of sections that came apart.

Sides are the animal's (CCF ML < midline = right) in the FACE-UP reading: for a face-down piece they swap."""
from __future__ import annotations

import numpy as np

from . import samples as SM

ML_MID = SM.ML_MID_UM


def make_masks(labels_vol: np.ndarray, label_ids: np.ndarray, bulb_ids: set) -> dict:
    """Boolean brain and olfactory-bulb masks (25 um, CCF order) from the compact label volume."""
    lut = np.isin(label_ids, list(bulb_ids))
    return {"brain": labels_vol > 0, "bulb": lut[labels_vol] & (labels_vol > 0)}


def _lookup(mask, ccf_um):
    idx = np.floor(ccf_um / 25.0).astype(int)
    ok = np.all((idx >= 0) & (idx < np.array(mask.shape)), axis=-1)
    out = np.zeros(idx.shape[:-1], bool)
    out[ok] = mask[idx[ok, 0], idx[ok, 1], idx[ok, 2]]
    return out


def describe(ccf_cells: np.ndarray, A: np.ndarray, masks: dict, cell_um: float = 100.0) -> dict:
    """ccf_cells (N, 3): predicted CCF um of the piece's cells; A: the piece's fitted canvas affine (for its plane).
    Returns side, part, fractions and completeness."""
    right = float((ccf_cells[:, 2] < ML_MID).mean())
    bulb = float(_lookup(masks["bulb"], ccf_cells).mean())
    side = "right" if right > 0.85 else ("left" if right < 0.15 else "both")
    part = "bulb" if bulb > 0.8 else ("brain" if bulb < 0.2 else "both")
    # the brain's cross-section on the piece's plane: sample the plane over a 20 x 20 mm grid at 100 um
    u, v = A[0] / np.linalg.norm(A[0]), A[1] / np.linalg.norm(A[1])
    c = ccf_cells.mean(0)
    g = np.arange(-100, 100) * cell_um
    P = c + g[:, None, None] * u + g[None, :, None] * v
    inside = _lookup(masks["brain"], P.reshape(-1, 3))
    area_plane = inside.sum() * cell_um ** 2
    # the piece's own area: cells are 100 um on the canvas, the plane's scale may differ slightly
    s = np.sqrt(abs(np.linalg.det(A[:2] @ A[:2].T)) ** 0.5) / SM.PX_UM
    area_piece = len(ccf_cells) * (SM.STRIDE * SM.PX_UM * s) ** 2
    return {"side": side, "part": part, "right_frac": right, "bulb_frac": bulb,
            "completeness": float(area_piece / max(area_plane, 1.0))}
