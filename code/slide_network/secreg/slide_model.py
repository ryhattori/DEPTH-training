"""Finding the sections on a slide and grouping their pieces with one network.

Input: a slide overview at slides.PX_UM (25 um/px), normalised (slides.normalise), one channel. Output per pixel:
tissue (logit), a centre heatmap (logit; a peak at each section's centre - the mean of all its pieces' pixels) and
the offset (rows, cols; units of OFFSET_SCALE px) from the pixel to its section's centre. A section's pieces point
at one centre, so they come out as one section however far apart they lie (Panoptic-DeepLab's centre voting).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import ndimage as ndi

OFFSET_SCALE = 100.0
CENTRE_SIGMA = 10.0                 # px, the centre heatmap's Gaussian


class Block(nn.Module):
    def __init__(self, cin, cout, stride=1, dil=1):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, stride, dil, dil, bias=False)
        self.b1 = nn.BatchNorm2d(cout)
        self.c2 = nn.Conv2d(cout, cout, 3, 1, dil, dil, bias=False)
        self.b2 = nn.BatchNorm2d(cout)
        self.skip = None if (cin == cout and stride == 1) else nn.Sequential(
            nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        y = F.relu(self.b1(self.c1(x)))
        y = self.b2(self.c2(y))
        return F.relu(y + (x if self.skip is None else self.skip(x)))


class SlideNet(nn.Module):
    """A U-Net: encoder to 1/32 with dilated context at the bottom (a section is ~400 px across), decoder back to
    1/2, heads upsampled to full resolution."""

    def __init__(self, width=(32, 64, 128, 192, 256, 256)):
        super().__init__()
        w = width
        self.stem = nn.Sequential(nn.Conv2d(1, w[0], 3, 1, 1, bias=False), nn.BatchNorm2d(w[0]), nn.ReLU())
        self.enc = nn.ModuleList([nn.Sequential(Block(w[i], w[i + 1], 2), Block(w[i + 1], w[i + 1]))
                                  for i in range(len(w) - 1)])
        self.context = nn.Sequential(Block(w[-1], w[-1], dil=2), Block(w[-1], w[-1], dil=4))
        self.dec = nn.ModuleList([Block(w[i + 1] + w[i], w[i]) for i in range(len(w) - 2, 0, -1)])
        self.head = nn.Sequential(nn.Conv2d(w[1], 64, 3, 1, 1), nn.ReLU(), nn.Conv2d(64, 4, 1))

    def forward(self, x):
        skips = [self.stem(x)]
        for e in self.enc:
            skips.append(e(skips[-1]))
        y = self.context(skips[-1])
        for i, d in enumerate(self.dec):
            s = skips[-2 - i]
            y = d(torch.cat([F.interpolate(y, size=s.shape[-2:], mode="bilinear", align_corners=False), s], 1))
        y = self.head(y)                                            # at 1/2
        return F.interpolate(y, size=x.shape[-2:], mode="bilinear", align_corners=False)


def targets(section: np.ndarray, sigma: float = CENTRE_SIGMA) -> dict:
    """Training targets from a slide's section map (int, -1 glass): tissue, centre heatmap, offsets (2, H, W),
    and the centres themselves. Centres are the full section's, so a crop keeps them right."""
    h, w = section.shape
    heat = np.zeros((h, w), np.float32)
    off = np.zeros((2, h, w), np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    m = section >= 0
    s = section[m].astype(np.int64)
    n = np.bincount(s)
    ids = np.nonzero(n)[0]
    centres = list(zip(np.bincount(s, yy[m])[ids] / n[ids], np.bincount(s, xx[m])[ids] / n[ids]))
    for k, (cy, cx) in zip(ids, centres):
        m = section == k
        off[0][m] = (cy - yy[m]) / OFFSET_SCALE
        off[1][m] = (cx - xx[m]) / OFFSET_SCALE
        r = int(3 * sigma)
        r0, r1, c0, c1 = int(max(0, cy - r)), int(min(h, cy + r + 1)), int(max(0, cx - r)), int(min(w, cx + r + 1))
        if r1 > r0 and c1 > c0:
            g = np.exp(-((yy[r0:r1, c0:c1] - cy) ** 2 + (xx[r0:r1, c0:c1] - cx) ** 2) / (2 * sigma ** 2))
            heat[r0:r1, c0:c1] = np.maximum(heat[r0:r1, c0:c1], g)
    return {"tissue": section >= 0, "heat": heat, "offset": off, "centres": np.asarray(centres, np.float32)}


def loss(pred: torch.Tensor, tissue: torch.Tensor, heat: torch.Tensor, offset: torch.Tensor,
         valid: torch.Tensor | None = None) -> dict:
    """pred (B, 4, H, W); tissue (B, H, W) bool; heat (B, H, W); offset (B, 2, H, W); valid (B, H, W) bool or
    None: pixels to learn from (a real slide's truth is unsure where two pieces' boxes overlap)."""
    t = tissue.float()
    v = torch.ones_like(t) if valid is None else valid.float()
    nv = v.sum().clamp(min=1)
    lt = (F.binary_cross_entropy_with_logits(pred[:, 0], t, reduction="none") * v).sum() / nv
    p = torch.sigmoid(pred[:, 0]) * v
    tv = t * v
    dice = 1 - (2 * (p * tv).sum((1, 2)) + 1) / (p.sum((1, 2)) + tv.sum((1, 2)) + 1)
    hp = torch.sigmoid(pred[:, 1])
    lh = ((((hp - heat) ** 2) * (1 + 20 * heat)) * v).sum() / nv   # the peaks weigh more than the flat glass
    lo = (F.smooth_l1_loss(pred[:, 2:4], offset, reduction="none", beta=0.05).sum(1) * tv).sum() / tv.sum().clamp(min=1)
    total = lt + dice.mean() + 50 * lh + lo
    return {"total": total, "tissue": lt.detach(), "dice": dice.mean().detach(), "heat": lh.detach(),
            "offset": lo.detach()}


def _outline_contacts(sec: np.ndarray) -> np.ndarray:
    """(section, neighbour + 1) counts over 4-neighbour pixel pairs along each section's outline; column 0 = glass."""
    pairs = []
    for a, b in ((sec[1:], sec[:-1]), (sec[:-1], sec[1:]), (sec[:, 1:], sec[:, :-1]), (sec[:, :-1], sec[:, 1:])):
        d = (a >= 0) & (a != b)
        pairs.append(np.stack([a[d], b[d]], 1))
    p = np.concatenate(pairs).astype(np.int64)
    n = int(sec.max()) + 1
    cnt = np.zeros((n, n + 1), np.int64)
    np.add.at(cnt, (p[:, 0], p[:, 1] + 1), 1)
    return cnt


def instances(pred: np.ndarray, tissue_thr: float = 0.5, heat_thr: float = 0.2, nms_px: int = 41,
              min_px: int = 600, max_vote_px: float = 60.0, piece_erode: int | None = 1, split_share: float = 0.2,
              split_border: float = 0.5, enclosed: float | None = 0.5) -> np.ndarray:
    """The section map (int16, -1 glass) from the network's output (4, H, W, logits/offsets): centres = heatmap
    peaks; each tissue pixel goes to the centre nearest where it votes; tissue whose vote is far from every centre
    (or with no centre at all) becomes a section of its own per connected piece. Unless piece_erode is None, each
    connected piece of the tissue mask shrunk by piece_erode px then goes wholly to the section most of it went to -
    except a piece several sections each hold >= split_share of, every two with a border between them shorter than
    split_border x sqrt(the smaller one's px): sections touching, not one section's votes mixed in patches. Sections
    never lie inside one another, so (unless enclosed is None) a section whose outline borders another section for
    >= enclosed of its length joins it, smallest first; sections under min_px are debris (glass)."""
    tis = pred[0] >= np.log(tissue_thr / (1 - tissue_thr))
    tis = ndi.binary_opening(tis, iterations=1)
    heat = 1 / (1 + np.exp(-np.clip(pred[1], -50, 50)))
    peaks = (heat == ndi.maximum_filter(heat, size=nms_px)) & (heat >= heat_thr)
    cy, cx = np.nonzero(peaks)
    out = np.full(tis.shape, -1, np.int16)
    ys, xs = np.nonzero(tis)
    if len(ys) == 0:
        return out
    vy = ys + pred[2][ys, xs] * OFFSET_SCALE
    vx = xs + pred[3][ys, xs] * OFFSET_SCALE
    n = 0
    if len(cy):
        d2 = (vy[:, None] - cy[None]) ** 2 + (vx[:, None] - cx[None]) ** 2 if len(ys) * len(cy) < 4e8 else None
        if d2 is None:                                              # very large slides: in chunks
            j = np.empty(len(ys), np.int64)
            dmin = np.empty(len(ys))
            for s in range(0, len(ys), 200000):
                dd = (vy[s:s + 200000, None] - cy[None]) ** 2 + (vx[s:s + 200000, None] - cx[None]) ** 2
                j[s:s + 200000], dmin[s:s + 200000] = dd.argmin(1), dd.min(1)
        else:
            j, dmin = d2.argmin(1), d2.min(1)
        near = dmin <= max_vote_px ** 2
        out[ys[near], xs[near]] = j[near]
        n = len(cy)
    rest = tis & (out < 0)                                          # tissue no centre claims: one section per piece
    lab, k = ndi.label(rest)
    out[rest] = lab[rest] - 1 + n
    if piece_erode is not None:                                     # sections rarely touch: a connected
        core = ndi.binary_erosion(tis, iterations=piece_erode) if piece_erode else tis   # piece is one section, the
        lab, k = ndi.label(core)                                    # one most of it votes for; pieces are found on the
        if k:                                                       # mask shrunk by piece_erode px, as near sections
            o = out[core].astype(np.int64)                          # can fuse in it at 25 um/px; the rim follows its
            cnt = np.zeros((k + 1, int(o.max()) + 1), np.int64)     # nearest core
            np.add.at(cnt, (lab[core], o), 1)
            sec_of = cnt.argmax(1)
            core_sec = np.where(core, sec_of[lab], -1)
            for i, sl in enumerate(ndi.find_objects(lab), 1):       # but sections can touch: a piece several
                many = np.nonzero(cnt[i] >= split_share * cnt[i].sum())[0]   # sections each hold >= split_share of,
                if len(many) < 2:                                   # every two meeting along a short border (not
                    continue                                        # mixed in patches), stays split between them
                m = lab[sl] == i                                    # (all of them: three touching sections in a
                o = out[sl]                                         # row, 28 Oct 141926 slot 4, were joined when
                parts = [m & (o == s) for s in many]                # only the two largest were looked at)
                short = True
                for x in range(len(many)):
                    for y in range(x + 1, len(many)):
                        a, b = parts[x], parts[y]
                        border = (a[1:] & b[:-1]).sum() + (a[:-1] & b[1:]).sum() + (a[:, 1:] & b[:, :-1]).sum() + \
                            (a[:, :-1] & b[:, 1:]).sum()
                        short &= bool(border < split_border * np.sqrt(min(cnt[i, many[x]], cnt[i, many[y]])))
                if short:
                    cs = core_sec[sl]
                    for s, p in zip(many, parts):
                        cs[p] = s
            d, (iy, ix) = ndi.distance_transform_edt(~core, return_indices=True)
            near = tis & (d <= piece_erode + 1)
            out[near] = core_sec[iy[near], ix[near]]
    if enclosed is not None:                                        # a patch inside another section (28 Oct
        while out.max() >= 1:                                       # 141133 slot 4: a flap's inner part) is part
            cnt = _outline_contacts(out)                            # of it
            size = np.bincount(out[out >= 0], minlength=cnt.shape[0])
            frac = cnt[:, 1:] / np.maximum(cnt.sum(1, keepdims=True), 1)
            np.fill_diagonal(frac, 0)
            t = frac.argmax(1)
            cand = [s for s in np.argsort(size) if size[s] and frac[s, t[s]] >= enclosed and size[s] < size[t[s]]]
            if not cand:
                break
            out[out == cand[0]] = t[cand[0]]
    # drop sections too small to be one (debris specks), renumber
    ids, counts = np.unique(out[out >= 0], return_counts=True)
    keep = ids[counts >= min_px]
    lut = np.full(int(out.max()) + 2, -1, np.int16)
    lut[keep] = np.arange(len(keep))
    return lut[out]


def score(pred_map: np.ndarray, true_map: np.ndarray, share: float = 0.2) -> dict:
    """Sections found vs truth on one slide. A true section is `exact` when one predicted section holds >= 80% of it
    and is >= 80% it (IoU-like both ways). A false join: a predicted section holding >= `share` of each of two true
    sections; a missed join: a true section with >= `share` of it in each of two predicted sections."""
    t_ids = np.unique(true_map[true_map >= 0])
    p_ids = np.unique(pred_map[pred_map >= 0])
    both = (true_map >= 0) & (pred_map >= 0)
    if len(t_ids) == 0:
        return {"true": 0, "found": len(p_ids), "exact": 0, "false_joins": 0, "missed_joins": 0, "missed": 0}
    nt, npd = int(true_map.max()) + 1, int(max(pred_map.max(), 0)) + 1
    cm = np.zeros((nt, npd), np.int64)
    np.add.at(cm, (true_map[both], pred_map[both]), 1)
    t_size = np.bincount(true_map[true_map >= 0], minlength=nt)
    p_size = np.bincount(pred_map[pred_map >= 0], minlength=npd)
    ft = cm / np.maximum(t_size[:, None], 1)                        # share of the true section in each prediction
    fp = cm / np.maximum(p_size[None], 1)                           # share of the prediction that is that section
    exact = int(((ft >= 0.8) & (fp >= 0.8)).any(1)[t_ids].sum())
    false_joins = int(sum(max(0, int((ft[:, j] >= share).sum()) - 1) for j in p_ids))
    missed_joins = int(sum(max(0, int((ft[i] >= share).sum()) - 1) for i in t_ids))
    missed = int((ft[t_ids].sum(1) < 0.5).sum())
    return {"true": len(t_ids), "found": len(p_ids), "exact": exact, "false_joins": false_joins,
            "missed_joins": missed_joins, "missed": missed}
