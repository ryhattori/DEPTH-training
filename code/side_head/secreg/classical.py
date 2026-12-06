"""Classical in-plane refinement (Stage B baseline): register the atlas slice on the predicted plane to the
section image with SimpleITK (2-D affine, Mattes mutual information, multi-resolution, tissue-masked), and fold
the result into the placement. Optionally a B-spline stage after the affine (a displacement field).

All in canvas pixels (25 um/px): A maps canvas px -> CCF um (ccf = [x, y, 1] @ A)."""
from __future__ import annotations

import numpy as np

from . import geometry as G
from . import samples as SM


def atlas_slice(vol: np.ndarray, A: np.ndarray, size: int = SM.SIZE, voxel_um: float = 25.0) -> np.ndarray:
    ys, xs = np.mgrid[0:size, 0:size]
    X = np.column_stack([xs.ravel() + 0.5, ys.ravel() + 0.5, np.ones(xs.size)])
    return G.sample_volume(vol, voxel_um, (X @ A).reshape(size, size, 3), order=1)


def refine_affine(image: np.ndarray, mask: np.ndarray, A: np.ndarray, nissl: np.ndarray, iters: int = 200,
                  max_shrink: int = 4, mode: str = "intensity"):
    """image (canvas, tissue bright), mask (canvas tissue) and the placement A. Returns (A', info).

    mode "intensity": atlas Nissl slice vs the image, Mattes MI inside the tissue (stain must look like Nissl);
    mode "outline": the atlas brain mask on the plane vs the image's tissue mask, both smoothed, mean squares over
    the whole canvas - stain-agnostic, fits only the outline (pass the 0/1 brain volume as `nissl`)."""
    import SimpleITK as sitk
    from scipy import ndimage as ndi
    mov = atlas_slice(nissl, A).astype(np.float32)
    fix = image.astype(np.float32)
    if mode == "outline":
        fix = ndi.gaussian_filter(mask.astype(np.float32), 3)
        mov = ndi.gaussian_filter((mov > 0.5).astype(np.float32), 3)
    if mask.sum() < 200 or mov.max() <= 0:
        return A, {"ok": False}
    f, m = sitk.GetImageFromArray(fix), sitk.GetImageFromArray(mov)
    fm = sitk.GetImageFromArray(mask.astype(np.uint8))
    reg = sitk.ImageRegistrationMethod()
    if mode == "outline":
        reg.SetMetricAsMeanSquares()
    else:
        reg.SetMetricAsMattesMutualInformation(32)
        reg.SetMetricFixedMask(fm)
    reg.SetMetricSamplingStrategy(reg.RANDOM)
    reg.SetMetricSamplingPercentage(0.3, seed=1)
    reg.SetInterpolator(sitk.sitkLinear)
    reg.SetOptimizerAsRegularStepGradientDescent(learningRate=1.0, minStep=1e-4, numberOfIterations=iters,
                                                 relaxationFactor=0.6, gradientMagnitudeTolerance=1e-6)
    reg.SetOptimizerScalesFromPhysicalShift()
    shr = [s for s in (4, 2, 1) if s <= max_shrink]
    reg.SetShrinkFactorsPerLevel(shr)
    reg.SetSmoothingSigmasPerLevel([s / 2 for s in shr])
    cy, cx = np.array(np.nonzero(mask)).mean(1)
    tx = sitk.AffineTransform(2)
    tx.SetCenter((float(cx), float(cy)))
    reg.SetInitialTransform(tx, inPlace=True)
    before = reg.MetricEvaluate(f, m)
    reg.Execute(f, m)
    after = reg.GetMetricValue()
    # ITK: a fixed point p maps to moving point T(p) = M (p - c) + c + t; the moving image is the atlas slice whose
    # pixel q sits at CCF [q, 1] @ A. So canvas p -> CCF [T(p), 1] @ A.
    M = np.array(tx.GetMatrix()).reshape(2, 2)
    c = np.array(tx.GetCenter())
    t = np.array(tx.GetTranslation())
    off = c + t - M @ c
    T3 = np.vstack([np.column_stack([M.T, np.zeros(2)]), [*off, 1.0]])       # [p, 1] @ T3 = [T(p), 1]
    # ITK puts pixel centres at integer coordinates, our canvas at +0.5: p_itk = p - 0.5
    Sm = np.array([[1, 0, 0], [0, 1, 0], [-0.5, -0.5, 1.0]])
    Sp = np.array([[1, 0, 0], [0, 1, 0], [0.5, 0.5, 1.0]])
    A2 = Sm @ T3 @ Sp @ A
    return A2, {"ok": True, "metric_before": float(before), "metric_after": float(after),
                "scale": float(np.sqrt(abs(np.linalg.det(M)))), "shift_px": float(np.linalg.norm(t))}
