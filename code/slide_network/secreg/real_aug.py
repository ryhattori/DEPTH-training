"""Damage and mounting augmentation for REAL training canvases (Allen), with exact labels.

A real canvas comes with per-cell CCF coordinates (3, 128, 128) and a tissue fraction per cell. Every operation here
is a backward map of canvas pixels, applied to the image and to the coordinate map alike, so the labels stay exact:
  - split into pieces: at the midline (from the ML coordinate), cortex | olfactory part (atlas labels at the
    coordinates), or along a random line; left / right bulbs apart; pieces moved apart (never overlapping, as on a
    slide), turned, sometimes mirrored (face-up target: ML reflected, as tools/train_stage_a.augment does), some
    dropped;
  - rotation by any angle, smooth warp of the whole mount;
  - tissue lost: holes, tears, chunks from the edge; debris specks.
The same rules as the synthetic generator (secreg/synth.py, the author's mounting facts): pieces never overlap; L/R and
bulb/cortex splits common, often mirrored.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from . import samples as SM
from .synth import _blur, _smooth_noise


@dataclass
class RealAugConfig:
    p_any: float = 0.7              # share of real samples augmented here at all
    p_split: float = 0.45
    split_kinds: tuple = (("midline", 0.55), ("olfactory", 0.25), ("line", 0.2))
    p_cap_lr: float = 0.5           # a cortex cap that came off: also split into left / right
    p_rest_lr: float = 0.6          # olfactory split: the rest (frontal cortex) also in left / right halves -> 4 pieces
    p_lone_bulb: float = 0.0        # olfactory split: only the bulb piece(s) on the slide (the rest lost / elsewhere)
    p_partial_bulb: float = 0.0     # a bulb piece broken across (keep one side of a line through it)
    p_bulb_lr: float = 0.85         # olfactory piece: left / right bulbs apart too
    p_piece_mirror: float = 0.4
    p_drop: float = 0.2
    p_touch: float = 0.0          # pieces pushed together until they just touch (a seam, no gap)
    p_flatten: float = 0.0        # a piece flattened on the glass: squashed along its own DV axis, spread across it
    flatten_dv: tuple = (0.75, 0.95)   # scale along the piece's DV direction
    flatten_ml: tuple = (1.0, 1.2)     # scale across it
    p_rotate: float = 0.6           # any-angle rotation (else small)
    small_rot_deg: float = 10.0
    warp_px: tuple = (0.0, 8.0)     # smooth warp amplitude (canvas px, 25 um)
    p_holes: float = 0.3
    p_tears: float = 0.3
    p_edge_loss: float = 0.4
    edge_loss_px: tuple = (4.0, 20.0)
    p_debris: float = 0.5
    lab_kinds: tuple = ("bubble", "strand", "blob", "film", "rim")   # also "texfilm" (tissue-textured band)   # which of them _lab_artefacts draws from
    p_lab: float = 0.0            # lab-slide artefacts against / on the section: bubbles, strands, saturated blobs,
                                  # dust films along an edge, a dim or bright rim (outer layer / pia) - see _lab_artefacts


class RealAug:
    def __init__(self, atlas=None, cfg: RealAugConfig | None = None, device="cuda"):
        self.atlas = atlas
        self.cfg = cfg or RealAugConfig()
        self.dev = torch.device(device)
        n = SM.SIZE
        ys, xs = torch.meshgrid(torch.arange(n, device=self.dev, dtype=torch.float32) + 0.5,
                                torch.arange(n, device=self.dev, dtype=torch.float32) + 0.5, indexing="ij")
        self.pix = torch.stack([xs, ys], -1)                                   # (H, W, 2) pixel centres
        cc = torch.from_numpy(SM.cell_centres().astype(np.float32)).to(self.dev)
        self.cells = cc                                                        # (h, w, 2)

    # ---- sampling helpers (positions in canvas px)
    @staticmethod
    def _grid(pos, size):
        return (pos / size * 2 - 1)[None]

    def _sample_img(self, img_hw, pos):
        return F.grid_sample(img_hw[None, None], self._grid(pos, SM.SIZE), mode="bilinear", padding_mode="zeros",
                             align_corners=False)[0, 0]

    def _sample_cells(self, co_3hw, valid_hw, pos):
        """Valid-weighted bilinear lookup of the cell coordinate map at canvas positions `pos` (..., 2)."""
        vf = valid_hw.float()[None, None]
        g = self._grid(pos, SM.SIZE)                       # the cell grid spans the same canvas extent
        num = F.grid_sample((co_3hw * vf[0])[None], g, mode="bilinear", padding_mode="zeros", align_corners=False)[0]
        den = F.grid_sample(vf, g, mode="bilinear", padding_mode="zeros", align_corners=False)[0, 0]
        return num / den.clamp(min=1e-6), den > 0.999

    # ---- one sample
    def __call__(self, img_u8, co_i16, ti_u8, rng: np.random.Generator, extras: bool = False):
        """img (512, 512) uint8, co (3, 128, 128) int16, ti (128, 128) uint8 on the device -> same, augmented.
        extras: also (tissue mask (512, 512) bool, piece of each cell (128, 128) long, -1 none; mirrored per piece)."""
        out = self._call(img_u8, co_i16, ti_u8, rng)
        if not extras:
            return out[:3]
        if len(out) == 3:                     # left as it was: one piece, not mirrored
            n = SM.SIZE
            frac = out[2].float() / 255.0
            mask = F.interpolate(frac[None, None], size=(n, n), mode="bilinear", align_corners=False)[0, 0] > 0.5
            own = torch.where(out[1][0] != SM.INVALID, 0, -1)
            return out[0], out[1], out[2], mask, own, [False]
        return out

    def _call(self, img_u8, co_i16, ti_u8, rng):
        c = self.cfg
        if rng.random() >= c.p_any:
            return img_u8, co_i16, ti_u8
        n = SM.SIZE
        img = img_u8.float() / 255.0
        valid = co_i16[0] != SM.INVALID
        co = torch.where(valid[None], co_i16.float(), torch.zeros_like(co_i16, dtype=torch.float32))
        frac = ti_u8.float() / 255.0
        mask0 = F.interpolate(frac[None, None], size=(n, n), mode="bilinear", align_corners=False)[0, 0] > 0.5
        if mask0.sum() < 2000:
            return img_u8, co_i16, ti_u8
        # pixel-level coordinates of the source (for the split regions)
        cpx, cpx_ok = self._sample_cells(co, valid, self.pix)
        cpx = cpx.permute(1, 2, 0)                                             # (H, W, 3) AP, DV, ML
        regions = self._split(rng, mask0 & cpx_ok, cpx)
        if len(regions) > 1:            # a break leaves no slivers: open each piece (radius 3 px = 75 um)
            regions = [self._open(r, 3) for r in regions]
        # one rigid move per piece (source px -> output px): p = R (s - cen) + cen + d
        cen_all = self._centroid(mask0)
        pieces = []
        for reg in regions:
            m = mask0 & reg
            if m.sum() < 300:
                continue
            cen = self._centroid(m)
            if len(regions) > 1:
                th = math.radians(rng.uniform(-180, 180) if rng.random() < 0.3 else rng.normal(0, 20))
                mir = rng.random() < c.p_piece_mirror          # each piece flips on its own
                away = cen - cen_all
                away = away / (np.linalg.norm(away) + 1e-6)
                d = away * rng.uniform(8, 50) + rng.normal(0, 8, 2)
            else:
                th, mir, d = 0.0, False, np.zeros(2)
            R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
            if mir:
                R = R @ np.diag([-1.0, 1.0])
            if len(regions) > 1 and rng.random() < c.p_flatten:
                R = R @ self._flatten(rng, m & cpx_ok, cpx)
            pieces.append({"region": reg, "cen": cen, "R": R, "d": d, "mirror": mir})
        if len(pieces) > 1 and rng.random() < c.p_drop:
            keep = sorted(rng.choice(len(pieces), int(rng.integers(1, len(pieces))), replace=False))
            pieces = [pieces[i] for i in keep]
        if not pieces:
            return img_u8, co_i16, ti_u8
        # global: rotation about the canvas centre, then a smooth warp (backward displacement)
        thg = math.radians(rng.uniform(-180, 180) if rng.random() < c.p_rotate else rng.normal(0, c.small_rot_deg))
        Rg = torch.tensor([[math.cos(thg), -math.sin(thg)], [math.sin(thg), math.cos(thg)]], device=self.dev)
        amp = c.warp_px[0] + (c.warp_px[1] - c.warp_px[0]) * rng.uniform(0, 1) ** 1.5
        cells = int(rng.integers(3, 7))
        warp = torch.stack([_smooth_noise(rng, n, n, cells, self.dev), _smooth_noise(rng, n, n, cells, self.dev)], -1) * amp
        mid = torch.tensor([n / 2, n / 2], device=self.dev)

        def to_mount(q):                     # output px -> the mount before global rotation / warp
            qw = q + F.grid_sample(warp.permute(2, 0, 1)[None], self._grid(q, n), mode="bilinear",
                                   padding_mode="border", align_corners=False)[0].permute(1, 2, 0)
            return (qw - mid) @ Rg + mid      # rows: x @ Rg == Rg^T x  (inverse rotation)

        def to_src(qm, pc):                  # mount px -> source px for piece pc
            Rinv = torch.tensor(np.linalg.inv(pc["R"]), device=self.dev, dtype=torch.float32)
            cen = torch.tensor(pc["cen"], device=self.dev, dtype=torch.float32)
            d = torch.tensor(pc["d"], device=self.dev, dtype=torch.float32)
            return (qm - cen - d) @ Rinv.T + cen

        q_pix, q_cell = to_mount(self.pix), to_mount(self.cells)
        out_img = torch.zeros(n, n, device=self.dev)
        out_mask = torch.zeros(n, n, dtype=torch.bool, device=self.dev)
        owner = torch.full((n, n), -1, dtype=torch.long, device=self.dev)
        placed = []
        # touching mount: pieces start where they were cut (only turned / flipped) and are pushed out in small steps
        # until they no longer overlap - two pieces pressed together along a seam, as lab sections often lie
        touch = len(pieces) > 1 and rng.random() < c.p_touch
        if touch:
            for pc in pieces:
                pc["d"] = np.zeros(2)
        for k, pc in enumerate(pieces):
            for attempt in range(40 if touch else 12):  # pieces never overlap: push a piece out until it is clear
                s = to_src(q_pix, pc)
                m = (self._sample_img((mask0 & pc["region"]).float(), s) > 0.5)
                if not out_mask.any():
                    break
                gap = out_mask if touch else F.max_pool2d(out_mask.float()[None, None], 13, 1, 6)[0, 0] > 0
                if not (m & gap).any():
                    break
                away = pc["cen"] - cen_all
                away = away / (np.linalg.norm(away) + 1e-6) if np.linalg.norm(away) > 1 else rng.normal(0, 1, 2)
                pc["d"] = pc["d"] + away / (np.linalg.norm(away) + 1e-6) * (2 if touch else 12)
            else:
                continue                      # no room: this piece is not on the slide
            out_img = torch.where(m, self._sample_img(img, s), out_img)
            out_mask |= m
            owner = torch.where(m, torch.tensor(len(placed), device=self.dev), owner)
            placed.append(pc)
        if not placed:
            return img_u8, co_i16, ti_u8
        # damage on the mount
        out_mask = self._damage(rng, out_mask)
        out_img = out_img * out_mask
        if rng.random() < c.p_debris:
            out_img = self._debris(rng, out_img, out_mask)
        if rng.random() < c.p_lab:
            out_img = self._lab_artefacts(rng, out_img, out_mask)
        # labels per output cell: the piece owning most of the cell's tissue pixels
        own = owner.where(out_mask, torch.tensor(-1, device=self.dev))
        h = n // SM.STRIDE
        frac_new = out_mask.float().reshape(h, SM.STRIDE, h, SM.STRIDE).mean((1, 3))
        co_new = torch.full((3, h, h), float(SM.INVALID), device=self.dev)
        ok_new = torch.zeros(h, h, dtype=torch.bool, device=self.dev)
        best = torch.zeros(h, h, device=self.dev)
        own_cell = torch.full((h, h), -1, dtype=torch.long, device=self.dev)
        for k, pc in enumerate(placed):
            share = (own == k).float().reshape(h, SM.STRIDE, h, SM.STRIDE).mean((1, 3))
            take = (share > best) & (share > 0)
            if not take.any():
                continue
            cs, ok = self._sample_cells(co, valid, to_src(q_cell, pc))
            if pc["mirror"]:                  # face-up target of a mirrored piece: ML reflected
                cs = torch.cat([cs[:2], 2 * SM.ML_MID_UM - cs[2:]], 0)
            co_new = torch.where(take[None], cs, co_new)
            ok_new = torch.where(take, ok, ok_new)
            best = torch.where(take, share, best)
            own_cell = torch.where(take, torch.tensor(k, device=self.dev), own_cell)
        ok_new &= (frac_new >= 0.25) & (best >= 0.5 * frac_new)
        co_new = torch.where(ok_new[None], co_new.round(), torch.full_like(co_new, float(SM.INVALID)))
        own_cell = torch.where(ok_new, own_cell, torch.full_like(own_cell, -1))
        return ((out_img.clamp(0, 1) * 255).round().to(torch.uint8), co_new.to(torch.int16),
                (frac_new * 255).round().to(torch.uint8), out_mask, own_cell, [bool(pc["mirror"]) for pc in placed])

    # ---- pieces
    def _flatten(self, rng, m, cpx):
        """2x2 (source px) squashing a piece along its own anatomical DV direction (the gradient of its DV coordinate
        in the image) and spreading it across - a loose cap flattening on the glass. Labels stay exact (pixels move,
        their atlas points with them)."""
        c = self.cfg
        ys, xs = torch.nonzero(m, as_tuple=True)
        if len(xs) < 50:
            return np.eye(2)
        k = torch.randperm(len(xs), device=xs.device)[:2000]
        X = torch.stack([xs[k].float(), ys[k].float(), torch.ones(len(k), device=xs.device)], 1)
        g = torch.linalg.lstsq(X, cpx[ys[k], xs[k], 1][:, None]).solution[:2, 0].cpu().numpy()
        if np.linalg.norm(g) < 1e-6:
            return np.eye(2)
        nv = g / np.linalg.norm(g)                       # DV direction in source px
        tv = np.array([-nv[1], nv[0]])
        sdv, sml = rng.uniform(*c.flatten_dv), rng.uniform(*c.flatten_ml)
        return np.eye(2) + (sdv - 1) * np.outer(nv, nv) + (sml - 1) * np.outer(tv, tv)

    @staticmethod
    def _open(r, rad):
        x = r.float()[None, None]
        k = 2 * rad + 1
        x = -F.max_pool2d(-x, k, 1, rad)
        x = F.max_pool2d(x, k, 1, rad)
        return x[0, 0] > 0.5

    @staticmethod
    def _centroid(m):
        ys, xs = torch.nonzero(m, as_tuple=True)
        return np.array([xs.float().mean().item() + 0.5, ys.float().mean().item() + 0.5])

    def _split(self, rng, m, cpx):
        """Smooth piece regions (bool H x W) of the source canvas."""
        c = self.cfg
        whole = [torch.ones_like(m)]
        if rng.random() >= c.p_split:
            return whole
        kinds, ps = zip(*c.split_kinds)
        kind = rng.choice(kinds, p=np.array(ps) / sum(ps))
        tissue = max(1, int(m.sum()))
        right = cpx[..., 2] < SM.ML_MID_UM

        def big(r):
            return int((m & r).sum()) >= 0.12 * tissue

        if kind == "cortex" and self.atlas is not None:
            # the cortex cap comes off along the white matter (frontal sections: dorsal / lateral cortex pieces)
            _, lab = self.atlas.sample(cpx)
            grp = self.atlas.group_of_label[lab.long().clamp(0, len(self.atlas.label_ids) - 1)]
            # 1 = Isocortex; tissue labelled just outside the brain is its surface rim (registration offset)
            ctx = ((grp == 1) | (lab == 0)) & m
            ctx = F.avg_pool2d(ctx.float()[None, None], 9, 1, 4)[0, 0] > 0.5
            if big(ctx) and big(~ctx):
                if rng.random() < c.p_cap_lr and big(ctx & right) and big(ctx & ~right):
                    return [~ctx, ctx & right, ctx & ~right]
                return [~ctx, ctx]
            kind = "midline"
        if kind == "olfactory" and self.atlas is not None:
            _, lab = self.atlas.sample(cpx)
            olf = torch.isin(lab, self.atlas.olfactory_labels) & m
            olf = F.avg_pool2d(olf.float()[None, None], 9, 1, 4)[0, 0] > 0.5        # a break line, not every label
            if big(olf) and big(~olf & (lab > 0)):
                # the typical frontal mount: two frontal-cortex halves and two bulbs, each flipping on its own
                inb = F.avg_pool2d(((lab > 0) & m).float()[None, None], 9, 1, 4)[0, 0] > 0.5   # not the noise halo
                rest = ~olf & inb
                regs = ([rest & right, rest & ~right] if rng.random() < c.p_rest_lr and big(rest & right)
                        and big(rest & ~right) else [rest])
                if rng.random() < c.p_lone_bulb:                  # lone bulbs: the frontal part is not on the slide
                    regs = []
                bulbs = ([olf & right, olf & ~right] if rng.random() < c.p_bulb_lr and big(olf & right)
                         and big(olf & ~right) else [olf])
                out_b = []
                for b in bulbs:
                    if rng.random() < c.p_partial_bulb:           # a bulb broken across: one side of a line
                        cb = torch.tensor(self._centroid(m & b), device=self.dev, dtype=torch.float32)
                        ang = rng.uniform(0, 2 * math.pi)
                        nrm = torch.tensor([math.cos(ang), math.sin(ang)], device=self.dev)
                        half = ((self.pix - cb) @ nrm) > rng.uniform(-0.3, 0.3) * math.sqrt(max(1, int((m & b).sum())))
                        if int((m & b & half).sum()) >= 0.4 * int((m & b).sum()):
                            b = b & half
                    out_b.append(b)
                return (regs + out_b) if (regs or len(out_b) > 0) else whole
            kind = "midline"
        if kind == "midline":
            if big(right) and big(~right):
                return [right, ~right]
            kind = "line"
        # a random straight break near the middle of the tissue
        ang = rng.uniform(0, 2 * math.pi)
        nrm = torch.tensor([math.cos(ang), math.sin(ang)], device=self.dev)
        cen = torch.tensor(self._centroid(m), device=self.dev, dtype=torch.float32)
        side = ((self.pix - cen) @ nrm) > rng.uniform(-0.15, 0.15) * math.sqrt(tissue)
        if big(side) and big(~side):
            return [side, ~side]
        return whole

    # ---- damage
    def _damage(self, rng, mask):
        c = self.cfg
        n = SM.SIZE
        if rng.random() < c.p_holes:
            for _ in range(int(rng.integers(1, 4))):
                f = _smooth_noise(rng, n, n, int(rng.integers(8, 20)), self.dev)
                mask = mask & ~(f > rng.uniform(2.0, 2.8))
        if rng.random() < c.p_tears:
            for _ in range(int(rng.integers(1, 3))):
                f = _smooth_noise(rng, n, n, int(rng.integers(3, 7)), self.dev)
                mask = mask & ~((f - rng.uniform(-0.5, 0.5)).abs() < rng.uniform(0.02, 0.06))
        if rng.random() < c.p_edge_loss:
            depth = rng.uniform(*c.edge_loss_px)
            inner = _blur(mask.float(), depth / 2)
            near = mask & (inner < rng.uniform(0.6, 0.85))
            f = _smooth_noise(rng, n, n, int(rng.integers(4, 14)), self.dev)
            mask = mask & ~(near & (f > rng.uniform(0.0, 0.9)))
        # specks a cut left behind: drop small islands
        from scipy import ndimage as ndi
        mn = mask.cpu().numpy()
        lab, k = ndi.label(mn)
        if k > 1:
            sizes = np.bincount(lab.ravel())
            sizes[0] = 0
            mn = np.isin(lab, np.nonzero(sizes >= max(40, 0.02 * sizes.max()))[0])
            mask = torch.from_numpy(mn).to(self.dev)
        return mask

    def _lab_artefacts(self, rng, x, mask):
        """What lab slides show against or on the section (labels unchanged: tissue under an artefact keeps its atlas
        point, an artefact off the tissue is not tissue): an air bubble (bright rim, the tissue under it dimmed),
        a strand (a bright, near-saturated curvy thread, may cross the tissue), a large saturated blob touching the
        edge, a dust film (a faint smooth band hugging part of the edge), and a rim of different brightness along the
        tissue edge (the cell-sparse outer layer darker, or a bright pial surface)."""
        n = SM.SIZE
        yy, xx = self.pix[..., 1], self.pix[..., 0]
        mf = mask.float()[None, None]
        lvl = float(x[mask].median()) if mask.any() else 0.3
        lvl = max(lvl, 0.05)
        edge = mask & (F.max_pool2d(1 - mf, 3, 1, 1)[0, 0] > 0)
        ey, ex = torch.nonzero(edge, as_tuple=True)

        def at_edge():
            if len(ex) and rng.random() < 0.8:
                j = int(rng.integers(len(ex)))
                return ex[j].item() + rng.normal(0, 4), ey[j].item() + rng.normal(0, 4)
            return tuple(rng.uniform(0, n, 2))

        kinds = list(self.cfg.lab_kinds)
        for k in rng.choice(kinds, size=int(rng.integers(1, min(4, len(kinds) + 1) if len(kinds) > 1 else 2)), replace=True):
            if k == "bubble":
                cx, cy = at_edge()
                r = rng.uniform(5, 25)
                d = torch.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
                w = rng.uniform(0.7, 2.0)
                inside = torch.sigmoid((r - d) / 0.7)
                x = x * (1 - inside * rng.uniform(0.2, 0.7))                    # tissue under it dimmed
                x = x + lvl * rng.uniform(1.0, 3.0) * torch.exp(-((d - r) ** 2) / (2 * w * w))
            elif k == "strand":
                cx, cy = at_edge()
                th = rng.uniform(0, 2 * math.pi)
                pts = []
                for _ in range(int(rng.integers(30, 150))):
                    pts.append((cx, cy))
                    th += rng.normal(0, 0.12)
                    cx, cy = cx + math.cos(th), cy + math.sin(th)
                P = torch.tensor(pts, device=self.dev, dtype=torch.float32)[::2]
                d2 = ((self.pix[..., None, :] - P[None, None]) ** 2).sum(-1).min(-1).values
                w = rng.uniform(1.0, 3.0)
                x = torch.maximum(x, lvl * rng.uniform(2.0, 4.0) * torch.exp(-d2 / (2 * w * w)))
            elif k == "blob":
                cx, cy = at_edge()
                r = rng.uniform(4, 14)
                d2 = (xx - cx) ** 2 + (yy - cy) ** 2
                x = torch.maximum(x, lvl * rng.uniform(2.5, 5.0) * torch.sigmoid((r * r - d2) / (2 * r)))
            elif k == "film" and mask.any():
                wpx = int(rng.integers(2, 8))
                band = (F.max_pool2d(mf, 2 * wpx + 1, 1, wpx)[0, 0] > 0) & ~mask
                c = self._centroid(mask)
                ang = torch.atan2(yy - float(c[1]), xx - float(c[0]))
                a0, span = rng.uniform(-math.pi, math.pi), rng.uniform(0.5, 2.5)
                sector = torch.remainder(ang - a0, 2 * math.pi) < span
                noise = 0.5 + 0.5 * torch.sigmoid(_smooth_noise(rng, n, n, int(rng.integers(4, 12)), self.dev))
                x = torch.where(band & sector, lvl * rng.uniform(0.3, 0.8) * noise, x)
            elif k == "texfilm" and mask.any():
                # a band beyond part of the edge that LOOKS like tissue (the section's own texture, copied from a
                # random place inside it, somewhat dimmer) - dust / medium / meninges films that lab slides show; it
                # stays non-tissue in the labels, so the network learns that tissue-like texture there is not tissue
                wpx = int(rng.integers(3, 11))
                band = (F.max_pool2d(mf, 2 * wpx + 1, 1, wpx)[0, 0] > 0) & ~mask
                c = self._centroid(mask)
                ang = torch.atan2(yy - float(c[1]), xx - float(c[0]))
                a0, span = rng.uniform(-math.pi, math.pi), rng.uniform(0.4, 2.0)
                band &= torch.remainder(ang - a0, 2 * math.pi) < span
                ys, xs = torch.nonzero(mask, as_tuple=True)
                if band.any() and len(xs):
                    by, bx = torch.nonzero(band, as_tuple=True)
                    j = int(rng.integers(len(xs)))
                    dy, dx = int(ys[j]) - int(by.float().mean()), int(xs[j]) - int(bx.float().mean())
                    src = torch.roll(x, shifts=(-dy, -dx), dims=(0, 1))
                    srcm = torch.roll(mask, shifts=(-dy, -dx), dims=(0, 1))
                    soft = torch.sigmoid(_smooth_noise(rng, n, n, int(rng.integers(3, 8)), self.dev) * 2)
                    val = torch.where(srcm, src, lvl * torch.ones_like(x)) * rng.uniform(0.4, 1.0) * (0.6 + 0.4 * soft)
                    x = torch.where(band, val, x)
            elif k == "rim" and mask.any():
                wpx = int(rng.integers(2, 8))
                inner = -F.max_pool2d(-mf, 2 * wpx + 1, 1, wpx)[0, 0] > 0
                rim = mask & ~inner
                x = torch.where(rim, x * (rng.uniform(0.35, 0.8) if rng.random() < 0.6 else rng.uniform(1.3, 2.0)), x)
        return x

    def _debris(self, rng, x, mask):
        n = SM.SIZE
        yy, xx = self.pix[..., 1], self.pix[..., 0]
        ys, xs = torch.nonzero(mask, as_tuple=True)
        for _ in range(int(rng.integers(1, 5))):
            if len(xs) and rng.random() < 0.6:
                j = int(rng.integers(len(xs)))
                cx, cy = xs[j].item() + rng.normal(0, 8), ys[j].item() + rng.normal(0, 8)
            else:
                cx, cy = rng.uniform(0, n, 2)
            r = rng.uniform(0.7, 3.0) if rng.random() < 0.85 else rng.uniform(6, 15)
            amp = rng.uniform(0.5, 1.2) if r < 4 else rng.uniform(0.1, 0.4)
            x = x + amp * torch.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * r ** 2))
        return x
