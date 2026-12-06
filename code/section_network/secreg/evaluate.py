"""Metrics on canvas samples: dense coordinate error and the error of the fitted plane(s), per section (um)."""
from __future__ import annotations

import numpy as np

from . import fit as FT
from . import samples as SM


def section_errors(pred: dict, ccf_t: np.ndarray, valid: np.ndarray, pieces: bool = False) -> dict:
    """pred: numpy ccf (3, H, W), log_b (H, W), tissue (H, W) for one section; ccf_t (3, H, W); valid (H, W).
    Returns the median / p90 over the section's valid cells of the dense error and of the plane error."""
    e_dense = np.linalg.norm(pred["ccf"] - ccf_t, axis=0)[valid]
    fits = FT.fit_prediction(pred["ccf"], pred["log_b"], pred["tissue"], pieces=pieces)
    cen = SM.cell_centres(ccf_t.shape[-1])
    plane = np.full(ccf_t.shape[1:] + (3,), np.nan)
    if pieces and len(fits) > 1:                    # each valid cell takes the fit of its nearest piece
        from scipy import ndimage as ndi
        lab = np.zeros(valid.shape, int)
        for k, (_, cm) in enumerate(fits):
            lab[cm] = k + 1
        _, (iy, ix) = ndi.distance_transform_edt(lab == 0, return_indices=True)
        near = lab[iy, ix]
        for k, (A, _) in enumerate(fits):
            sel = near == k + 1
            plane[sel] = np.column_stack([cen[sel], np.ones(sel.sum())]) @ A
    else:
        A = fits[0][0]
        plane = (np.concatenate([cen, np.ones(cen.shape[:2] + (1,))], -1) @ A)
    e_plane = np.linalg.norm(plane[valid] - ccf_t.transpose(1, 2, 0)[valid], axis=1)
    if len(e_dense) == 0:
        return {}
    return {"dense_med": float(np.median(e_dense)), "dense_p90": float(np.percentile(e_dense, 90)),
            "plane_med": float(np.median(e_plane)), "plane_p90": float(np.percentile(e_plane, 90))}


def summarise(rows: list) -> dict:
    rows = [r for r in rows if r]
    if not rows:
        return {}
    out = {}
    for k in rows[0]:
        v = np.array([r[k] for r in rows])
        out[k] = float(np.median(v))
        if k.endswith("_med"):
            out[k[:-4] + "_p90_of_sections"] = float(np.percentile(v, 90))
    out["n"] = len(rows)
    return out
