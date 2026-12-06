"""Per-section summary of a Stage A prediction for the series model, and re-posing a section on a given plane.

A plane is (normal n, pointing posterior; ap_c = AP where it crosses the brain's centre line DV = 4000 um,
ML = 5700 um). Tilts as in geometry.plane_angles: ml_tilt = atan2(n_ml, n_ap), dv_tilt = atan2(n_dv, n_ap).
"""
from __future__ import annotations

import math

import numpy as np

from . import fit as FT
from . import samples as SM

CENTRE_DV, CENTRE_ML = 4000.0, SM.ML_MID_UM
N_FEAT = 10


def plane_from_normal_point(n, p):
    n = np.asarray(n, float)
    n = n / np.linalg.norm(n)
    if n[0] < 0:
        n = -n
    ap_c = p[0] - (n[1] * (CENTRE_DV - p[1]) + n[2] * (CENTRE_ML - p[2])) / n[0]
    return {"ap_c": float(ap_c), "ml_tilt": math.degrees(math.atan2(n[2], n[0])),
            "dv_tilt": math.degrees(math.atan2(n[1], n[0]))}


def normal_of(ml_tilt, dv_tilt):
    n = np.array([1.0, math.tan(math.radians(dv_tilt)), math.tan(math.radians(ml_tilt))])
    return n / np.linalg.norm(n)


def plane_point(ap_c):
    return np.array([ap_c, CENTRE_DV, CENTRE_ML])


def section_features(pred: dict, tissue_cells: np.ndarray | None = None):
    """pred: ccf (3, H, W) um, log_b (H, W), tissue (H, W) logits. Returns (features (N_FEAT,), plane dict)."""
    p = 1 / (1 + np.exp(-pred["tissue"]))
    m = (p > 0.5) if tissue_cells is None else tissue_cells
    if m.sum() < 8:
        m = p >= np.sort(p.ravel())[-8]
    P = pred["ccf"][:, m].T
    w = (p[m] / np.exp(np.clip(pred["log_b"][m], 1, 9)))
    w = w / w.sum()
    c = (P * w[:, None]).sum(0)
    X = P - c
    cov = (X * w[:, None]).T @ X
    evals, evecs = np.linalg.eigh(cov)
    n = evecs[:, 0]
    pl = plane_from_normal_point(n, c)
    rms = math.sqrt(max(evals[0], 1e-6))
    sd_dv, sd_ml = math.sqrt(max(cov[1, 1], 1e-6)), math.sqrt(max(cov[2, 2], 1e-6))
    mlb = float((pred["log_b"][m] * w).sum())
    f = np.array([pl["ap_c"] / 1000 - 6.6, pl["ml_tilt"] / 5, pl["dv_tilt"] / 5, math.log(rms) - 4,
                  mlb - 4, math.log(m.sum()) - 7, sd_ml / 1000 - 2, sd_dv / 1000 - 1.5,
                  c[1] / 1000 - 4, (c[2] - CENTRE_ML) / 1000], np.float32)
    return f, pl


def repose(pred: dict, plane: dict, tissue_cells: np.ndarray | None = None, pieces: bool = False):
    """Project the predicted coordinates onto `plane` and fit the canvas affine(s) again: the section keeps its
    own in-plane pose but lies on the series' plane. Returns fit_prediction's [(A, cells)]."""
    n = normal_of(plane["ml_tilt"], plane["dv_tilt"])
    p0 = plane_point(plane["ap_c"])
    c = pred["ccf"]
    d = np.tensordot(n, c - p0[:, None, None], axes=1)
    proj = c - n[:, None, None] * d[None]
    return FT.fit_prediction(proj, pred["log_b"], pred["tissue"], pieces=pieces, tissue_cells=tissue_cells)
