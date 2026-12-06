"""Series step without training: the sections of one brain share one cutting angle, and their positions follow
the (known) section order. Given per-section anchorings (face-up) and section numbers:

1. the cutting direction (plane normal) of the brain = robust mean of the sections' normals (weighted, outliers
   down-weighted);
2. each section's plane is turned about its own centre onto that normal (in-plane pose kept);
3. AP of the plane centres vs section number: robust straight line (Huber IRLS; constant spacing); each section
   is moved along AP onto the line unless `keep_ap_within_um` of it already.
"""
from __future__ import annotations

import numpy as np

from . import geometry as G


def _normal(a):
    u, v = G.qn_to_ccf(a[3:6], True), G.qn_to_ccf(a[6:9], True)
    n = np.cross(u, v)
    n = n / np.linalg.norm(n)
    return n if n[0] > 0 else -n                       # pointing posterior


def _rotation(a_vec, b_vec):
    """Rotation matrix taking unit a_vec to unit b_vec (Rodrigues)."""
    v = np.cross(a_vec, b_vec)
    c = float(np.dot(a_vec, b_vec))
    if np.linalg.norm(v) < 1e-12:
        return np.eye(3)
    k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + k + k @ k * (1 / (1 + c))


def _robust_mean_direction(ns, w, iters=8, delta_deg=3.0):
    m = (ns * w[:, None]).sum(0)
    m /= np.linalg.norm(m)
    for _ in range(iters):
        ang = np.degrees(np.arccos(np.clip(ns @ m, -1, 1)))
        wi = w * np.minimum(1.0, delta_deg / np.maximum(ang, 1e-6))
        m = (ns * wi[:, None]).sum(0)
        m /= np.linalg.norm(m)
    return m


def _robust_line(x, y, iters=10, delta=150.0):
    X = np.column_stack([x, np.ones_like(x)])
    w = np.ones_like(y)
    coef = np.zeros(2)
    for _ in range(iters):
        sw = np.sqrt(w)
        coef, *_ = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)
        r = np.abs(X @ coef - y)
        w = np.minimum(1.0, delta / np.maximum(r, 1e-6))
    return coef


def _robust_smooth(x, y, h, iters=10, delta=150.0, reject=500.0):
    """AP as a smooth function of section number: robust (Huber, and off beyond `reject` um) local-linear fit with a
    Gaussian kernel of `h` sections. Follows spacing that changes along the series (a straight line cannot), while a
    single section far off still does not pull it. Returns the fitted AP at x."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    c = _robust_line(x, y)                  # start from the robust line's weights, so outliers start out weak
    r = np.abs(c[0] * x + c[1] - y)
    w = np.where(r > reject, 0.0, np.minimum(1.0, delta / np.maximum(r, 1e-6)))
    fit = y.copy()
    for _ in range(iters):
        for i, xi in enumerate(x):
            k = np.exp(-0.5 * ((x - xi) / h) ** 2) * w
            X = np.column_stack([x - xi, np.ones_like(x)])
            sk = np.sqrt(k)
            coef, *_ = np.linalg.lstsq(X * sk[:, None], y * sk, rcond=None)
            fit[i] = coef[1]
        r = np.abs(fit - y)
        w = np.where(r > reject, 0.0, np.minimum(1.0, delta / np.maximum(r, 1e-6)))
    return fit


def refine_series(anchorings: dict, numbers: dict, weights: dict | None = None, share_angle: bool = True,
                  fix_ap: bool = True, keep_ap_within_um: float = 0.0, smooth_h: float | None = None) -> dict:
    """anchorings {key: (9,)}, numbers {key: section number} -> refined {key: (9,)}. smooth_h: AP on a robust smooth
    curve in section number (kernel width, sections) instead of a straight line."""
    keys = [k for k in anchorings if k in numbers]
    if len(keys) < 3:
        return dict(anchorings)
    A = {k: np.asarray(anchorings[k], float).copy() for k in keys}
    w = np.array([1.0 if weights is None else weights.get(k, 1.0) for k in keys])
    if share_angle:
        ns = np.array([_normal(A[k]) for k in keys])
        n_brain = _robust_mean_direction(ns, w)
        for k, n in zip(keys, ns):
            a = A[k]
            c = a[0:3] + a[3:6] / 2 + a[6:9] / 2
            R_ccf = _rotation(n, n_brain)
            u = G.ccf_to_qn(R_ccf @ G.qn_to_ccf(a[3:6], True), True)
            v = G.ccf_to_qn(R_ccf @ G.qn_to_ccf(a[6:9], True), True)
            A[k] = np.concatenate([c - u / 2 - v / 2, u, v])
    if fix_ap:
        x = np.array([numbers[k] for k in keys], float)
        ap = np.array([G.plane_angles(A[k])["ap_um"] for k in keys])
        if smooth_h:
            target = _robust_smooth(x, ap, smooth_h)
        else:
            coef = _robust_line(x, ap)
            target = coef[0] * x + coef[1]
        for k, xi, api, ti in zip(keys, x, ap, target):
            d = ti - api
            if abs(d) > keep_ap_within_um:
                A[k][0:3] = A[k][0:3] + G.ccf_to_qn(np.array([d, 0.0, 0.0]), True)
    out = dict(anchorings)
    out.update(A)
    return out
