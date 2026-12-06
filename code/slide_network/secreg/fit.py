"""From a predicted coordinate map to anchorings: robust weighted affine fit (canvas px -> CCF um), per section or
per piece. An affine map of the image plane into 3-D is exactly a QuickNII anchoring (O, U, V)."""
from __future__ import annotations

import numpy as np

from . import geometry as G
from . import samples as SM


def fit_affine(xy: np.ndarray, ccf: np.ndarray, w: np.ndarray, iters: int = 6, delta_um: float = 150.0):
    """A (3, 3) with ccf ~ [x, y, 1] @ A, weighted least squares with Huber reweighting."""
    X = np.column_stack([xy, np.ones(len(xy))])
    wi = w.astype(float).copy()
    A = None
    for _ in range(iters):
        sw = np.sqrt(np.maximum(wi, 1e-12))[:, None]
        A, *_ = np.linalg.lstsq(X * sw, ccf * sw, rcond=None)
        r = np.linalg.norm(X @ A - ccf, axis=1)
        wi = w * np.minimum(1.0, delta_um / np.maximum(r, 1e-6))
    return A


def no_shear(A: np.ndarray, xy_centre: np.ndarray) -> np.ndarray:
    """The nearest placement without shear, like a QuickNII anchoring (U perpendicular to V; their lengths, i.e.
    any anisotropic scale, kept), about canvas point `xy_centre` (which keeps its position)."""
    M = np.column_stack([A[0], A[1]])                       # 3 x 2: CCF um per canvas px along x and y
    U, _, Vt = np.linalg.svd(M, full_matrices=False)
    Qo = U @ Vt
    lx, ly = np.linalg.norm(A[0]), np.linalg.norm(A[1])
    B = A.copy()
    B[0], B[1] = Qo[:, 0] * lx, Qo[:, 1] * ly
    c = np.array([xy_centre[0], xy_centre[1], 1.0])
    B[2] = c @ A - xy_centre[0] * B[0] - xy_centre[1] * B[1]
    return B


def face_up(A: np.ndarray) -> np.ndarray:
    """The face-up reading of an affine placement (ccf = [x, y, 1] @ A): if it is mirrored (U x V pointing
    posterior), reflect ML across the midline. FathomScan's face-down detection decides real mirroring."""
    n = np.cross(A[0], A[1])                          # U x V in CCF [AP, DV, ML]
    if n[0] <= 0:
        return A
    B = A.copy()
    B[:2, 2] = -A[:2, 2]
    B[2, 2] = 2 * SM.ML_MID_UM - A[2, 2]
    return B


def anchoring_from_A(A: np.ndarray, width: float, height: float) -> np.ndarray:
    return G.anchoring_from_affine(lambda xy: np.column_stack([xy, np.ones(len(xy))]) @ A, width, height)


def cell_pieces(mask_px: np.ndarray, min_px: int = 150, stride: int = SM.STRIDE) -> np.ndarray:
    """Pieces found at PIXEL resolution in a canvas tissue mask (pieces lie a few pixels apart - less than a cell),
    then given to cells by majority: (H/stride, W/stride) int labels, 0 = no tissue."""
    from scipy import ndimage as ndi
    lab, n = ndi.label(mask_px)
    if n == 0:
        return np.zeros((mask_px.shape[0] // stride, mask_px.shape[1] // stride), int)
    sizes = np.bincount(lab.ravel())
    keep = np.nonzero(sizes >= min_px)[0]
    keep = keep[keep > 0]
    remap = np.zeros(n + 1, int)
    remap[keep] = np.arange(1, len(keep) + 1)
    lab = remap[lab]
    h, w = lab.shape
    blocks = lab.reshape(h // stride, stride, w // stride, stride).transpose(0, 2, 1, 3).reshape(h // stride, w // stride, -1)
    counts = np.stack([(blocks == k).sum(-1) for k in range(1, len(keep) + 1)], -1)   # (h', w', K)
    out = counts.argmax(-1) + 1
    out[(blocks > 0).mean(-1) < 0.5] = 0
    return out


def fit_prediction(ccf_3hw: np.ndarray, log_b_hw: np.ndarray, tissue_logit_hw: np.ndarray,
                   pieces: bool = False, min_frac: float = 0.03, tissue_cells: np.ndarray | None = None,
                   piece_cells: np.ndarray | None = None, shear_free: bool = True):
    """Fit the canvas plane(s). Returns [(A, cell mask)] - one entry for the whole section, or one per piece
    (connected tissue components holding >= min_frac of the tissue) when `pieces`. `tissue_cells` (bool, H x W)
    replaces the network's tissue mask when the image's own mask is more trustworthy (e.g. a new domain)."""
    from scipy import ndimage as ndi
    p = 1 / (1 + np.exp(-tissue_logit_hw))
    m = p > 0.5 if tissue_cells is None else tissue_cells.copy()
    if tissue_cells is not None:
        p = np.where(tissue_cells, np.maximum(p, 0.5), p)
    if m.sum() < 10:
        m = p >= np.sort(p.ravel())[-10]
    w_all = p / np.exp(np.clip(log_b_hw, 1, 9))
    cen = SM.cell_centres(ccf_3hw.shape[-1])
    comps = [m]
    if pieces:
        if piece_cells is not None:                 # pieces found at pixel resolution (cell_pieces)
            lab, n = piece_cells, int(piece_cells.max())
        else:
            lab, n = ndi.label(ndi.binary_opening(m))
        sizes = np.bincount(lab.ravel(), minlength=n + 1)[1:]
        comps = [(lab == i + 1) & m for i in range(n) if sizes[i] >= min_frac * m.sum()] or [m]
    out = []
    for cm in comps:
        A = fit_affine(cen[cm], ccf_3hw[:, cm].T, w_all[cm])
        if shear_free:
            A = no_shear(A, (cen[cm] * w_all[cm][:, None]).sum(0) / w_all[cm].sum())
        out.append((face_up(A), cm))
    return out
