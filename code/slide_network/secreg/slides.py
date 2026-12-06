"""Synthetic slides for learning to find sections on a slide and group their pieces.

A slide is a synthetic brain's consecutive sections (synth.SectionSynth, one cutting angle and one animal per brain)
laid out as the lab mounts them: in rows, in cutting order, never overlapping, a section's pieces near each other
(hemispheres side by side, bulbs apart), neighbours sometimes almost touching. Each section is rendered as its tissue
signal alone; glass, haze, dust, fibres, bubbles, tile vignetting, uneven light, blur and noise are put on the slide
as a whole, so a faint section stays faint beside its neighbours.

Truth per slide pixel: `tissue` (bool) and `section` (int16, -1 on glass): every piece of one section has its id.
Haze, dust and bubbles are not tissue. Nothing here comes from the damage benchmark (tools/eval_damage_gt.py) or
from any test brain: the sections are drawn from the atlas.

Units: slide pixels of PX_UM (25 um, the synthetic sections' own pixel size).
"""
from __future__ import annotations

import math

import numpy as np
import torch
from scipy import ndimage as ndi

from . import synth as S

PX_UM = 25.0
TILE_UM = (3533.0, 2588.0)          # the lab's 4x field (acquisition.json), as synth._render


# ------------------------------------------------------------------------------------------- sections

class TissueSynth(S.SectionSynth):
    """SectionSynth whose image is the section's tissue signal alone (arbitrary units, 0 off tissue): DAPI-like
    level, nuclear grain, bright cut edge, dim deep tissue, smooth gain. No glass, debris, vignetting, noise or
    display range - the slide adds those."""

    def _render(self, rng, mask, nissl):
        c = self.cfg
        n = c.size
        dev = mask.device
        nis = nissl.clamp(0, 1.5)
        nis = nis / (nis + rng.uniform(0.4, 1.0))
        x = rng.uniform(0.2, 0.5) + rng.uniform(0.5, 1.2) * nis ** rng.uniform(0.7, 1.3)
        x = x * (1 + rng.uniform(0.05, 0.2) * torch.randn(n, n, device=dev))
        rim_w = rng.uniform(0.8, c.rim_width_px)
        d = S._dist_inside(mask)
        x = x + rng.uniform(0.0, c.rim_amp) * torch.exp(-d / rim_w) * mask
        if rng.random() < c.p_dim_interior:
            depth = S._blur(mask.float(), rng.uniform(6, 16))
            k = rng.uniform(0.2, 0.7)
            x = x * (1 - k * ((depth - 0.5) * 2).clamp(0, 1))
        x = x * mask
        x = x * (1 + 0.3 * S._smooth_noise(rng, n, n, int(rng.integers(2, 5)), dev) * rng.uniform(0, 1))
        return x.clamp(min=0)


def draw_series(rng, cfg: S.SynthConfig) -> dict:
    """One brain cut into a series as the lab mounts it: one cutting angle, parallel planes `spacing` apart,
    a run of 8-60 consecutive sections (a slide's worth or two)."""
    sd = cfg.tilt_wide_sd_deg if rng.random() < cfg.p_tilt_wide else cfg.tilt_sd_deg
    ml_tilt, dv_tilt = (float(np.clip(rng.normal(0, sd), -cfg.tilt_max_deg, cfg.tilt_max_deg)) for _ in range(2))
    _, _, nrm = S._plane_basis(ml_tilt, dv_tilt)
    spacing = float(rng.choice([40.0, 50.0, 60.0, 80.0, 100.0, 120.0, 150.0, 200.0]))
    n = int(rng.integers(8, 61))
    length = n * spacing
    lo = 200.0 if rng.random() < 0.35 else 1500.0               # the frontal end (bulbs) often on the slides
    ap0 = rng.uniform(lo, max(lo + 50.0, 13000.0 - length * abs(nrm[0])))
    centre0 = np.array([ap0, rng.uniform(3600, 4300), S.ML_MID_UM + rng.normal(0, 60)])
    offs = np.concatenate([[0.0], np.cumsum(spacing * (1 + rng.normal(0, 0.05, n - 1)))])
    return {"ml_tilt": ml_tilt, "dv_tilt": dv_tilt, "spacing_um": spacing,
            "centres": [(centre0 + o * nrm).tolist() for o in offs]}


def render_series(gen: TissueSynth, brain: int, seed_base: int = 70_000_000) -> list:
    """The series' sections, each cropped to its tissue: {'signal' float16, 'piece' int8 (-1 glass), 'kinds'}.
    Brain b uses rng [535353, b]; its section k uses seed seed_base + 1000 * b + k (disjoint from DEPTH's
    training seeds, which are 1e6 + i, 9e6 + i and 5e7 + 1000 b + k)."""
    ser = draw_series(np.random.default_rng([535353, brain]), gen.cfg)
    out = []
    for k, c in enumerate(ser["centres"]):
        s = gen.sample(seed_base + 1000 * brain + k, min_tissue_px=400,
                       plane={"centre": c, "ml_tilt": ser["ml_tilt"], "dv_tilt": ser["dv_tilt"]},
                       brain_seed=brain)
        m = s["mask"]
        if m.sum() < 400:
            continue
        ys, xs = np.nonzero(m)
        r0, r1, c0, c1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        out.append({"signal": s["image"][r0:r1, c0:c1].astype(np.float16),
                    "piece": s["piece"][r0:r1, c0:c1].astype(np.int8),
                    "kinds": [p["kind"] for p in s["meta"]["pieces"]], "cut_index": k})
    return out


# ------------------------------------------------------------------------------------------- layout

def _fits(occ: np.ndarray, m: np.ndarray, r: int, c: int, gap: int) -> bool:
    h, w = m.shape
    H, W = occ.shape
    if r < 0 or c < 0 or r + h > H or c + w > W:
        return False
    if gap > 0:
        m = ndi.binary_dilation(m, iterations=gap)
    return not (occ[r:r + h, c:c + w] & m).any()


def _pieces_of(sec: dict) -> list:
    """A section's pieces as (row, col, mask) in its own crop."""
    out = []
    for k in np.unique(sec["piece"]):
        if k < 0:
            continue
        m = sec["piece"] == k
        ys, xs = np.nonzero(m)
        r0, c0 = ys.min(), xs.min()
        out.append((int(r0), int(c0), m[r0:ys.max() + 1, c0:xs.max() + 1]))
    return out


def _inner_gap(moved: list) -> float:
    """The widest gap (px) between a section's pieces: each piece's distance to its nearest other piece, the max."""
    if len(moved) < 2:
        return 0.0
    h = max(r + m.shape[0] for r, _, m in moved)
    w = max(c + m.shape[1] for _, c, m in moved)
    lab = np.zeros((h, w), np.int16)
    for k, (r, c, m) in enumerate(moved):
        lab[r:r + m.shape[0], c:c + m.shape[1]][m] = k + 1
    return max(float(ndi.distance_transform_edt(~((lab > 0) & (lab != k + 1)))[lab == k + 1].min())
               for k in range(len(moved)))


def _slide_into_contact(occ, moved, r, c, dr, dc, reach):
    """How far (steps of (dr, dc), up to reach) the pieces at (r, c) can move before they would overlap tissue
    already placed: moved that far they touch it (or moved the full reach, touching nothing)."""
    k = 0
    while k < reach and all(_fits(occ, m, r + pr + (k + 1) * dr, c + pc + (k + 1) * dc, 0) for pr, pc, m in moved):
        k += 1
    return k


def layout(rng, sections: list, height: int, width: int, p_pieces_closer: float = 0.0, p_touch: float = 0.0,
           p_pack_up: float = 0.0) -> list:
    """Where each section's pieces go on a slide of height x width px: rows left to right in cutting order (either
    direction), a random gap between neighbours (sometimes 1-2 px), pieces sometimes spread further apart than the
    synth left them. With p_pieces_closer, that share of row neighbours are set further apart than the pieces within
    either of them (the lab mounts a section's pieces closer together than its neighbours; the rest stay ambiguous).
    p_touch (v8): that share of sections is pushed left into contact with what lies beside it (two sections touching
    on the slide: one connected piece of tissue at 25 um/px, 28 Oct slide 141926 slot 4); p_pack_up (v8): that share
    pushed up towards the row above, touching it where it reaches it (rows set close, a row of small sections over
    one of large ones). Never overlapping. Off (0): no draws, layouts as before.
    Returns [(section index, [(row, col, mask), ...])] for those that fit."""
    order = list(range(len(sections)))
    if rng.random() < 0.5:
        order.reverse()
    occ = np.zeros((height, width), bool)
    margin = int(rng.integers(8, 40))
    row_top, x, row_h = margin, margin, 0
    placed, prev = [], None                         # prev: (right edge, inner gap) of the row's last section
    for i in order:
        pcs = _pieces_of(sections[i])
        spread = rng.random() < 0.35
        moved = []
        for r0, c0, m in pcs:                       # optionally spread the pieces outward from the section's middle
            if spread and len(pcs) > 1:
                h, w = sections[i]["piece"].shape
                dr, dc = r0 + m.shape[0] / 2 - h / 2, c0 + m.shape[1] / 2 - w / 2
                norm = math.hypot(dr, dc) + 1e-6
                d = rng.uniform(0, 30)
                r0, c0 = int(round(r0 + dr / norm * d)), int(round(c0 + dc / norm * d))
            moved.append([r0, c0, m])
        rmin = min(p[0] for p in moved)
        cmin = min(p[1] for p in moved)
        for p in moved:
            p[0] -= rmin
            p[1] -= cmin
        sh = max(p[0] + p[2].shape[0] for p in moved)
        sw = max(p[1] + p[2].shape[1] for p in moved)
        gap = int(rng.integers(1, 3)) if rng.random() < 0.15 else int(np.clip(rng.lognormal(math.log(20), 0.6), 2, 90))
        inner = _inner_gap(moved) if p_pieces_closer > 0 else 0.0
        if prev is not None and rng.random() < p_pieces_closer:
            x = max(x, prev[0] + int(max(prev[1], inner)) + int(rng.integers(3, 20)))
        if x + sw + margin > width:                  # next row
            row_top += row_h + int(np.clip(rng.lognormal(math.log(20), 0.5), 3, 80))
            x, row_h, prev = margin, 0, None
        if row_top + sh + margin > height:
            break
        r_base = row_top + int(rng.integers(0, 12))
        c_base = x
        ok = False
        for shift in range(0, 200, 2):              # slide right until every piece is clear of the others
            if all(_fits(occ, m, r_base + r, c_base + shift + c, 1) for r, c, m in moved):
                c_base += shift
                ok = True
                break
        if not ok:
            continue
        if p_touch > 0 and rng.random() < p_touch:
            c_base -= _slide_into_contact(occ, moved, r_base, c_base, 0, -1, 80)
        if p_pack_up > 0 and rng.random() < p_pack_up:
            r_base -= _slide_into_contact(occ, moved, r_base, c_base, -1, 0, int(rng.integers(10, 120)))
        for r, c, m in moved:
            occ[r_base + r:r_base + r + m.shape[0], c_base + c:c_base + c + m.shape[1]] |= m
        placed.append((i, [(r_base + r, c_base + c, m) for r, c, m in moved]))
        x = c_base + sw + gap
        prev = (c_base + sw, inner)
        row_h = max(row_h, sh + (r_base - row_top))
    return placed


# ------------------------------------------------------------------------------------------- the slide

def _smooth(rng, h, w, cells):
    c = rng.standard_normal((cells + 1, max(2, int(cells * w / max(h, 1))) + 1)).astype(np.float32)
    return ndi.zoom(c, (h / c.shape[0], w / c.shape[1]), order=3)[:h, :w]


def _blob(rng, h, w, r_px):
    """A soft irregular blob of radius ~r_px, (h, w) float in 0..1, centred at random."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cy, cx = rng.uniform(0, h), rng.uniform(0, w)
    ang = np.arctan2(yy - cy, xx - cx)
    rad = r_px * (1 + 0.35 * sum(rng.normal(0, 0.5) * np.cos(k * ang + rng.uniform(0, 6.3)) for k in range(1, 5)))
    d = np.hypot(yy - cy, xx - cx) / np.maximum(rad, 1)
    return np.clip(1.5 - d, 0, 1) ** 1.5


def compose(rng, sections: list, height: int = 1000, width: int = 2800, p_pieces_closer: float = 0.0,
            p_touch: float = 0.0, p_pack_up: float = 0.0) -> dict:
    """A synthetic slide: {'image' float32 (raw, glass ~ its level), 'tissue' bool, 'section' int16}."""
    sig = np.zeros((height, width), np.float32)
    sec = np.full((height, width), -1, np.int16)
    for j, (i, pcs) in enumerate(layout(rng, sections, height, width, p_pieces_closer, p_touch, p_pack_up)):
        s = sections[i]
        gain = rng.uniform(0.08, 0.35) if rng.random() < 0.1 else rng.lognormal(0, 0.25)   # faint sections
        for (r, c, m), (r0, c0, _) in zip(pcs, _pieces_of(s)):
            h, w = m.shape
            src = s["signal"][r0:r0 + h, c0:c0 + w].astype(np.float32)
            view = sig[r:r + h, c:c + w]
            view[m] = src[m] * gain
            sec[r:r + h, c:c + w][m] = j
    tissue = sec >= 0
    x = sig
    # haze: faint glow on the glass (mounting medium, out of focus) - sometimes section-sized and grained like
    # tissue - never tissue
    for _ in range(int(rng.integers(0, 5))):
        size = rng.uniform(30, 200) if rng.random() < 0.6 else rng.uniform(5, 30)
        b = _blob(rng, height, width, size)
        grain = 1 + rng.uniform(0, 0.4) * rng.standard_normal((height, width)).astype(np.float32)
        x = x + rng.uniform(0.03, 0.3) * b * grain * ~tissue
    # dust specks and fibres, mostly on glass
    yy, xx = None, None
    for _ in range(int(rng.integers(0, 40))):
        cy, cx = rng.uniform(0, height), rng.uniform(0, width)
        rr = rng.uniform(0.6, 3.0) if rng.random() < 0.9 else rng.uniform(4, 12)
        k = int(rr * 3) + 1
        r0, r1, c0, c1 = int(max(0, cy - k)), int(min(height, cy + k + 1)), int(max(0, cx - k)), int(min(width, cx + k + 1))
        if r1 <= r0 or c1 <= c0:
            continue
        gy, gx = np.mgrid[r0:r1, c0:c1]
        x[r0:r1, c0:c1] += rng.uniform(0.3, 2.0) * np.exp(-((gy - cy) ** 2 + (gx - cx) ** 2) / (2 * rr ** 2))
    for _ in range(int(rng.integers(0, 6))):
        L = rng.uniform(10, 120)
        p0 = rng.uniform([0, 0], [height, width])
        ang = rng.uniform(0, 2 * math.pi)
        curv = rng.uniform(-0.05, 0.05)
        t = np.arange(0, L, 0.7)
        a = ang + curv * t
        pts = p0 + np.column_stack([np.cumsum(np.sin(a)), np.cumsum(np.cos(a))]) * 0.7
        line = np.zeros((height, width), np.float32)
        ok = (pts[:, 0] >= 0) & (pts[:, 0] < height) & (pts[:, 1] >= 0) & (pts[:, 1] < width)
        line[pts[ok, 0].astype(int), pts[ok, 1].astype(int)] = 1
        x = x + rng.uniform(0.3, 1.5) * ndi.gaussian_filter(line, rng.uniform(0.5, 1.2)) * 4
    for _ in range(int(rng.random() < 0.3) * int(rng.integers(1, 4))):              # bubbles
        cy, cx, r = rng.uniform(0, height), rng.uniform(0, width), rng.uniform(10, 80)
        gy, gx = np.ogrid[0:height, 0:width]
        d = np.sqrt((gy - cy) ** 2 + (gx - cx) ** 2)
        x = x * np.where(d < r, rng.uniform(0.6, 0.9), 1.0) + rng.uniform(0.1, 0.5) * np.exp(-(d - r) ** 2 / 2.0)
    n_small = int(rng.integers(5, 80)) if rng.random() < 0.7 else 0                 # small air bubbles: rings
    for _ in range(n_small):                                                          # (lab slides have dozens)
        cy, cx, r = rng.uniform(0, height), rng.uniform(0, width), rng.uniform(1.0, 5.0)
        k = int(r + 4)
        r0, r1, c0, c1 = int(max(0, cy - k)), int(min(height, cy + k + 1)), int(max(0, cx - k)), int(min(width, cx + k + 1))
        if r1 <= r0 or c1 <= c0:
            continue
        gy, gx = np.mgrid[r0:r1, c0:c1]
        d = np.sqrt((gy - cy) ** 2 + (gx - cx) ** 2)
        x[r0:r1, c0:c1] += rng.uniform(0.15, 0.8) * np.exp(-(d - r) ** 2 / (2 * 0.6 ** 2))
    # glass level, uneven light, tile vignetting
    glass = rng.uniform(0.0, 0.08)
    x = x + glass * (1 + 0.4 * _smooth(rng, height, width, 3))
    x = x * (1 + rng.uniform(0, 0.4) * _smooth(rng, height, width, int(rng.integers(2, 5))))
    px, py = TILE_UM[0] / PX_UM * rng.uniform(0.95, 1.05), TILE_UM[1] / PX_UM * rng.uniform(0.95, 1.05)
    if rng.random() < 0.5:
        px, py = py, px
    gy, gx = np.mgrid[0:height, 0:width].astype(np.float32)
    fx = ((gx + rng.uniform(0, px)) % px) / px - 0.5
    fy = ((gy + rng.uniform(0, py)) % py) / py - 0.5
    x = x * (1 - rng.uniform(0, 0.35) * (fx ** 2 + fy ** 2) * 2)
    x = ndi.gaussian_filter(x, rng.uniform(0.3, 1.2))
    peak = rng.uniform(200, 3000)
    x = rng.poisson(np.clip(x, 0, None) * peak).astype(np.float32) / peak
    x = x + rng.uniform(0.002, 0.02) * rng.standard_normal(x.shape).astype(np.float32)
    return {"image": x.astype(np.float32), "tissue": tissue, "section": sec}


def normalise(img: np.ndarray) -> np.ndarray:
    """A slide overview as the model reads it, whatever its units: glass (the median) at 0, the bright tissue's
    level (99.5th percentile) at 1, clipped to [-0.5, 3]. The same for synthetic and real slides."""
    img = np.asarray(img, np.float32)
    sub = img[::4, ::4]
    lo, hi = np.percentile(sub, 50), np.percentile(sub, 99.5)
    return np.clip((img - lo) / max(hi - lo, 1e-6), -0.5, 3.0).astype(np.float32)
