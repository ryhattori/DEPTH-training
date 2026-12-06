"""Clean real (Allen) training labels before use.

prep_allen's tissue mask keeps much of the background noise of the connectivity (STP) images, and in a few images
the whole tile frame, as "tissue"; those cells carry CCF labels outside the brain. And some sections are mis-registered
by Allen's one-transform-per-brain alignment (e.g. a section spread sideways on the slide). Here, per section:
  1. labelled cells whose CCF point is outside the atlas brain and more than `band` cells (100 um each) from any
     labelled in-brain cell are background, not tissue: label -> INVALID, tissue -> 0;
  2. the share of the remaining labelled cells outside the brain (within the band) measures how well the section
     fits its registration; the section is dropped when it exceeds `max_outside`.
"""
from __future__ import annotations

import numpy as np
import torch
from scipy import ndimage as ndi

from . import samples as SM


def clean(coords: np.ndarray, tissue: np.ndarray, atlas, band: int = 3, max_outside: float = 0.15,
          batch: int = 256):
    """coords (N, 3, h, w) int16 (face-up), tissue (N, h, w) uint8 -> (keep (N,) bool, outside share (N,),
    share of labelled cells removed as background (N,)). coords / tissue are cleaned in place."""
    n = len(coords)
    outside = np.zeros(n)
    removed = np.zeros(n)
    st = ndi.generate_binary_structure(2, 2)
    for s in range(0, n, batch):
        co = torch.from_numpy(coords[s:s + batch].astype(np.float32)).to(atlas.device)
        b, _, h, w = co.shape
        _, lab = atlas.sample(co.permute(0, 2, 3, 1).reshape(b * h, w, 3))
        inb = (lab.reshape(b, h, w) > 0).cpu().numpy()
        for j in range(b):
            i = s + j
            v = coords[i, 0] != SM.INVALID
            nv = max(1, int(v.sum()))
            near = ndi.binary_dilation(v & inb[j], st, iterations=band)
            bg = v & ~near
            coords[i][:, bg] = SM.INVALID
            tissue[i][bg] = 0
            v2 = v & ~bg
            removed[i] = bg.sum() / nv
            outside[i] = (v2 & ~inb[j]).sum() / max(1, int(v2.sum()))
    keep = (outside <= max_outside) & ((coords[:, 0] != SM.INVALID).sum((1, 2)) >= 100)
    return keep, outside, removed
