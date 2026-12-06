"""Coordinate conventions shared by every part of the project.

Frames
------
- CCF um: Allen CCFv3 reference space in micrometres, axes (AP, DV, ML) = Allen's (x, y, z); the same array
  order as BrainGlobe's `allen_mouse_*um` atlases (asr), so CCF um == BrainGlobe asr um.
- QuickNII voxels: 25-um CCFv3 voxels with x = ML, y = AP, z = DV, every axis reversed relative to CCF:
  qn = [456 - ml/25, 528 - ap/25, 320 - dv/25]  (FathomScan `quicknii_to_asr` is the inverse).
- Anchoring: QuickNII O, U, V (9 numbers, QuickNII voxels). The image point at pixel (x, y) of a W x H image
  lies at O + U * x / W + V * y / H (O = the image's top-left corner, U spans its width, V its height).

Allen alignments (checked against api/v2/image_to_reference to < 0.1 um):
  volume = [tsv 2x2 @ (x, y) + tsv_04/05, section_number * section_thickness]   (full-resolution pixels)
  ccf    = tvr 3x3 @ volume + tvr_09/10/11
"""
from __future__ import annotations

import numpy as np

QN_SHAPE = np.array([456.0, 528.0, 320.0])     # QuickNII x (ML), y (AP), z (DV) extents in 25-um voxels
QN_UM = 25.0


# ------------------------------------------------------------------------------------------- frames

def ccf_to_qn(p: np.ndarray, vector: bool = False) -> np.ndarray:
    """CCF um (..., 3) [AP, DV, ML] -> QuickNII voxels (..., 3) [x, y, z]."""
    p = np.asarray(p, float) / QN_UM
    ap, dv, ml = p[..., 0], p[..., 1], p[..., 2]
    if vector:
        return np.stack([-ml, -ap, -dv], -1)
    return np.stack([QN_SHAPE[0] - ml, QN_SHAPE[1] - ap, QN_SHAPE[2] - dv], -1)


def qn_to_ccf(q: np.ndarray, vector: bool = False) -> np.ndarray:
    """QuickNII voxels (..., 3) -> CCF um (..., 3) [AP, DV, ML]."""
    q = np.asarray(q, float)
    x, y, z = q[..., 0], q[..., 1], q[..., 2]
    if vector:
        return QN_UM * np.stack([-y, -z, -x], -1)
    return QN_UM * np.stack([QN_SHAPE[1] - y, QN_SHAPE[2] - z, QN_SHAPE[0] - x], -1)


# ------------------------------------------------------------------------------------------- anchorings

def anchoring_points(anchoring, width: float, height: float, xy: np.ndarray) -> np.ndarray:
    """QuickNII voxel coordinates of image pixels `xy` (N, 2) [x, y] for an image of width x height."""
    a = np.asarray(anchoring, float)
    o, u, v = a[0:3], a[3:6], a[6:9]
    xy = np.asarray(xy, float)
    return o + np.outer(xy[:, 0] / width, u) + np.outer(xy[:, 1] / height, v)


def anchoring_from_affine(pix_to_ccf, width: float, height: float) -> np.ndarray:
    """The anchoring of an image whose pixels map to CCF um by `pix_to_ccf(xy (N,2)) -> (N,3)` (affine)."""
    c = ccf_to_qn(pix_to_ccf(np.array([[0.0, 0.0], [width, 0.0], [0.0, height]])))
    return np.concatenate([c[0], c[1] - c[0], c[2] - c[0]])


def anchoring_crop(anchoring, width, height, x0, y0, x1, y1) -> np.ndarray:
    """Anchoring of the crop [x0, x1) x [y0, y1) of a width x height image (pixel coordinates)."""
    p = anchoring_points(anchoring, width, height, np.array([[x0, y0], [x1, y0], [x0, y1]], float))
    return np.concatenate([p[0], p[1] - p[0], p[2] - p[0]])


# ------------------------------------------------------------------------------------------- Allen

def allen_pixel_to_ccf(tsv, tvr, section_number: float, thickness_um: float, scale=1.0):
    """A function mapping pixels (N, 2) of an Allen section image downsampled by `scale` (2**downsample, or
    (sx, sy)) to CCF um (N, 3) [AP, DV, ML]."""
    scale = np.asarray(scale, float)
    tsv = np.asarray(tsv, float)
    tvr = np.asarray(tvr, float)
    m2, t2 = tsv[:4].reshape(2, 2), tsv[4:6]
    m3, t3 = tvr[:9].reshape(3, 3), tvr[9:12]
    z = section_number * thickness_um

    def f(xy):
        xy = np.asarray(xy, float) * scale
        v = xy @ m2.T + t2
        vol = np.column_stack([v, np.full(len(v), z)])
        return vol @ m3.T + t3
    return f


# ------------------------------------------------------------------------------------------- resampling

def sample_volume(vol: np.ndarray, voxel_um: float, ccf_um: np.ndarray, order: int = 1, cval: float = 0.0):
    """Values of a CCF-ordered (AP, DV, ML) volume at CCF um points (..., 3). Voxel i spans [i, i+1) * voxel_um,
    so its centre is at (i + 0.5) * voxel_um."""
    from scipy.ndimage import map_coordinates
    shp = ccf_um.shape[:-1]
    idx = ccf_um.reshape(-1, 3).T / voxel_um - 0.5
    out = map_coordinates(vol, idx, order=order, mode="constant", cval=cval, prefilter=False)
    return out.reshape(shp)


def slice_volume(vol: np.ndarray, voxel_um: float, anchoring, width: int, height: int, order: int = 1,
                 cval: float = 0.0) -> np.ndarray:
    """Resample a CCF volume on the plane of `anchoring`, one value per pixel centre of a width x height image."""
    ys, xs = np.mgrid[0:height, 0:width]
    xy = np.column_stack([xs.ravel() + 0.5, ys.ravel() + 0.5])
    p = qn_to_ccf(anchoring_points(anchoring, width, height, xy))
    return sample_volume(vol, voxel_um, p.reshape(height, width, 3), order=order, cval=cval)


# ------------------------------------------------------------------------------------------- metric

def point_errors_um(a_pred, a_true, width: float, height: float, xy: np.ndarray) -> np.ndarray:
    """Distance (um) between where two anchorings put each image pixel `xy` (N, 2)."""
    p = anchoring_points(a_pred, width, height, xy)
    t = anchoring_points(a_true, width, height, xy)
    return np.linalg.norm(p - t, axis=1) * QN_UM


def plane_angles(anchoring) -> dict:
    """AP position of the plane centre (um, CCF), and the two cutting angles (deg) of its normal from AP:
    ML tilt (rotation about DV) and DV tilt (rotation about ML)."""
    a = np.asarray(anchoring, float)
    o, u, v = a[0:3], a[3:6], a[6:9]
    c = qn_to_ccf(o + u / 2 + v / 2)
    n = np.cross(qn_to_ccf(u, True), qn_to_ccf(v, True))
    n = n / np.linalg.norm(n)
    if n[0] < 0:
        n = -n
    return {"ap_um": float(c[0]),
            "ml_tilt_deg": float(np.degrees(np.arctan2(n[2], n[0]))),
            "dv_tilt_deg": float(np.degrees(np.arctan2(n[1], n[0])))}
