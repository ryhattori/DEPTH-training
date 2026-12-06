"""Region canvases for the region model: the pieces of 2-3 neighbouring sections of one Allen series on one 512-px
canvas (25 um/px), as they lie on a slide - each section augmented on its own (split, turned, mirrored, moved,
damaged; secreg/real_aug.py), then set down where it overlaps nothing (pieces never overlap) with a small gap.
Labels, all exact, per 100-um cell: CCF coordinates (face-up, as now), the section each cell belongs to, and whether
its piece lies flipped relative to the larger part of its section (decidable only against the rest of the section:
a lone piece is never "flipped").
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F

from . import samples as SM


def neighbour_groups(meta, ap_max=3500.0):
    """Per Allen series (data_set_id), its sections in front of ap_max sorted by AP: list of index lists."""
    by = defaultdict(list)
    for i, m in enumerate(meta):
        if m.get("ap_um", 1e9) < ap_max:
            by[m["data_set_id"]].append((m["ap_um"], i))
    return [[i for _, i in sorted(v)] for v in by.values() if len(v) >= 2]


CLOSE_UM = 120.0    # series cut at about the lab's spacing (~100 um)


def group_spacing(meta, groups):
    """Median AP step (um) between consecutive sections of each group."""
    return np.array([float(np.median(np.diff([meta[i]["ap_um"] for i in g]))) for g in groups])


def pick_neighbours(groups, rng, k, spacing=None, close_p=0.0, adjacent_only=False):
    """k neighbouring sections of one series. close_p: chance of drawing from a series cut at <= CLOSE_UM (needs
    spacing); adjacent_only: consecutive sections only (else sometimes every other one)."""
    pool = np.arange(len(groups))
    if spacing is not None and close_p > 0 and rng.random() < close_p:
        close = np.nonzero(spacing <= CLOSE_UM)[0]
        if len(close):
            pool = close
    g = groups[int(rng.choice(pool))]
    k = min(k, len(g))
    s = int(rng.integers(0, len(g) - k + 1))
    step = 1 if adjacent_only else (int(rng.integers(1, 3)) if len(g) >= 2 * k else 1)
    idx = g[s::step][:k]
    return idx if len(idx) >= 2 else g[s:s + 2]


def compose(pool, idx, real_aug, rng, dev, gap_px=(3, 12), tries=40):
    """pool: train_stage_a.Pool (Allen); idx: pool indices of neighbouring sections. Returns (img u8 (512, 512),
    co i16 (3, 128, 128), ti u8 (128, 128), section id i8 (128, 128) -1 none, flipped i8 (128, 128) -1 none) or None
    if fewer than two sections fit."""
    n, h, st = SM.SIZE, SM.SIZE // SM.STRIDE, SM.STRIDE
    img = torch.zeros(n, n, dtype=torch.uint8, device=dev)
    occ = torch.zeros(n, n, dtype=torch.bool, device=dev)
    co = torch.full((3, h, h), SM.INVALID, dtype=torch.int16, device=dev)
    ti = torch.zeros(h, h, dtype=torch.uint8, device=dev)
    sec = torch.full((h, h), -1, dtype=torch.int8, device=dev)
    flip = torch.full((h, h), -1, dtype=torch.int8, device=dev)
    placed = 0
    order = list(range(len(idx)))
    rng.shuffle(order)
    for j in order:
        a_img, a_co, a_ti = pool.batch([idx[j]], dev)
        im, c3, t, mask, own, mirrors = real_aug(a_img[0], a_co[0], a_ti[0], rng, extras=True)
        if mask.sum() < 500:
            continue
        ys, xs = torch.nonzero(mask, as_tuple=True)
        y0, y1 = int(ys.min()) // st * st, (int(ys.max()) // st + 1) * st
        x0, x1 = int(xs.min()) // st * st, (int(xs.max()) // st + 1) * st
        hh, ww = y1 - y0, x1 - x0
        if hh > n or ww > n:
            continue
        g = int(rng.integers(gap_px[0], gap_px[1] + 1))
        near = F.max_pool2d(occ.float()[None, None], 2 * g + 1, 1, g)[0, 0] > 0 if occ.any() else occ
        m_crop = mask[y0:y1, x0:x1]
        spot = None
        for _ in range(tries):
            ty = int(rng.integers(0, (n - hh) // st + 1)) * st
            tx = int(rng.integers(0, (n - ww) // st + 1)) * st
            if not (near[ty:ty + hh, tx:tx + ww] & m_crop).any():
                spot = (ty, tx)
                break
        if spot is None:
            continue
        ty, tx = spot
        img[ty:ty + hh, tx:tx + ww] = torch.where(m_crop, im[y0:y1, x0:x1], img[ty:ty + hh, tx:tx + ww])
        occ[ty:ty + hh, tx:tx + ww] |= m_crop
        cy0, cx0, ch, cw, oy, ox = y0 // st, x0 // st, hh // st, ww // st, ty // st, tx // st
        cells = own[cy0:cy0 + ch, cx0:cx0 + cw] >= 0
        co[:, oy:oy + ch, ox:ox + cw] = torch.where(cells[None], c3[:, cy0:cy0 + ch, cx0:cx0 + cw],
                                                    co[:, oy:oy + ch, ox:ox + cw])
        ti[oy:oy + ch, ox:ox + cw] = torch.maximum(ti[oy:oy + ch, ox:ox + cw], t[cy0:cy0 + ch, cx0:cx0 + cw])
        sec[oy:oy + ch, ox:ox + cw] = torch.where(cells, torch.tensor(placed, dtype=torch.int8, device=dev),
                                                  sec[oy:oy + ch, ox:ox + cw])
        # flipped relative to the larger part of the section (by labelled cells)
        o = own[cy0:cy0 + ch, cx0:cx0 + cw]
        mir = torch.tensor(mirrors, device=dev)
        area = torch.bincount(o[o >= 0], minlength=len(mirrors)).float()
        ref = bool((area * mir.float()).sum() > (area * (~mir).float()).sum())
        f = torch.where(cells, (mir[o.clamp(min=0)] != ref).to(torch.int8), torch.full_like(o, -1, dtype=torch.int8))
        flip[oy:oy + ch, ox:ox + cw] = torch.where(cells, f, flip[oy:oy + ch, ox:ox + cw])
        placed += 1
    if placed < 2:
        return None
    return img, co, ti, sec, flip
