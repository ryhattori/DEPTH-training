"""Synthetic DAPI-like coronal sections with exact ground truth.

Every output pixel is mapped backwards to an exact CCF point: canvas pixel -> (piece's rigid move, mirror) ->
mounting distortion (smooth displacement) -> section frame (shrink, rotation, anisotropy) -> plane (centre +
two in-plane axes, tilted) -> point of this animal's brain -> (v2: the animal's brain differs from the atlas: a
smooth 3-D deformation, per-axis size) -> CCF um. Appearance comes from the Allen Nissl volume (cell density ~ DAPI) and
is then degraded like a 4x widefield scan (blur, tiles' vignetting, uneven illumination, noise, debris).

Ground truth per sample:
  coords (3, H, W) CCF um [AP, DV, ML] of each pixel (NaN outside tissue);  mask (H, W) tissue;
  piece (H, W) int (-1 background); per piece: the QuickNII anchoring of the whole canvas for that piece's
  rigid placement (exact apart from the smooth distortion), `mirrored`, and its kind (whole/left/right/...).

All randomness comes from one numpy Generator, so a sample is reproduced from its seed.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import geometry as G

ML_MID_UM = 5700.0          # CCFv3 midline (456 voxels x 25 um / 2)


# ------------------------------------------------------------------------------------------- atlas

class Atlas:
    """CCF volumes on a torch device, for sampling with grid_sample."""

    def __init__(self, atlas_dir, device="cpu", res: int = 25):
        d = Path(atlas_dir)
        self.res = float(res)
        nissl = np.load(d / f"nissl_{res}.npy").astype(np.float32)
        nissl /= np.percentile(nissl[nissl > 0], 99.5)
        labels = np.load(d / f"labels_{res}.npy")
        self.label_ids = np.load(d / f"label_ids_{res}.npy")
        self.shape = np.array(nissl.shape)                                  # (AP, DV, ML)
        self.device = torch.device(device)
        self.nissl = torch.from_numpy(np.clip(nissl, 0, 1.5))[None, None].to(self.device)
        self.labels = torch.from_numpy(labels.astype(np.float32))[None, None].to(self.device)
        graph = json.loads((d / "structure_graph_1.json").read_text())["msg"][0]
        self.desc = {}                                                     # acronym -> set of ids below

        def walk(n):
            ids = {n["id"]}
            for c in n.get("children", []):
                ids |= walk(c)
            self.desc[n["acronym"]] = ids
            return ids
        walk(graph)
        lut = {int(v): i for i, v in enumerate(self.label_ids)}
        self.ventricle_labels = torch.tensor(sorted(lut[i] for i in self.desc["VS"] if i in lut),
                                             device=self.device, dtype=torch.float32)
        def labels_of(acronyms):
            ids = set().union(*(self.desc.get(x, set()) for x in acronyms))
            return torch.tensor(sorted(lut[i] for i in ids if i in lut), device=self.device, dtype=torch.float32)
        # the olfactory bulb proper (main + accessory, olfactory nerve layer): sections with it can split there
        self.bulb_labels = labels_of(("MOB", "AOB", "onl"))
        # in OFC-level sections the cortex usually comes off the whole olfactory part: bulb + peduncle
        # (anterior olfactory nucleus, taenia tecta, dorsal peduncular area, lateral olfactory tract,
        # olfactory limb of the anterior commissure)
        self.olfactory_labels = labels_of(("MOB", "AOB", "onl", "AON", "TT", "DP", "lotg", "aco"))
        # major divisions, for stain / modality variation (which regions are bright differs between stains)
        self.groups = ("Isocortex", "OLF", "HPF", "CTXsp", "STR", "PAL", "TH", "HY", "MB", "P", "MY", "CB",
                       "fiber tracts")
        grp = np.zeros(len(self.label_ids), np.int64)                 # 0 = none of the groups
        for g, acr in enumerate(self.groups, 1):
            for i in self.desc.get(acr, set()):
                if i in lut:
                    grp[lut[i]] = g
        self.group_of_label = torch.from_numpy(grp).to(self.device)

    def sample(self, ccf_um: torch.Tensor):
        """Nissl (linear) and compact label (nearest) at CCF um points (H, W, 3)."""
        idx = ccf_um / self.res                                  # voxel units; voxel i spans [i, i+1)
        size = torch.tensor(self.shape[::-1].copy(), device=ccf_um.device, dtype=ccf_um.dtype)  # ML, DV, AP
        g = idx.flip(-1) / size * 2 - 1                          # grid_sample wants (x=ML, y=DV, z=AP)
        g = g[None, None]                                        # (1, 1, H, W, 3)
        nis = F.grid_sample(self.nissl, g, mode="bilinear", padding_mode="zeros", align_corners=False)[0, 0, 0]
        lab = F.grid_sample(self.labels, g, mode="nearest", padding_mode="zeros", align_corners=False)[0, 0, 0]
        return nis, lab


# ------------------------------------------------------------------------------------------- config

@dataclass
class SynthConfig:
    size: int = 512                      # canvas pixels (square)
    px_um: float = 25.0                  # canvas pixel size
    ap_range: tuple = (300.0, 13000.0)   # CCF AP of the plane centre
    p_front: float = 0.3                 # extra weight: olfactory bulb / frontal pole (AP < 3000)
    tilt_sd_deg: float = 4.0             # ML and DV cutting tilts ~ N(0, sd) ...
    tilt_wide_sd_deg: float = 10.0       # ... or, for a fraction p_tilt_wide of brains, N(0, wide sd)
    p_tilt_wide: float = 0.25
    tilt_max_deg: float = 20.0
    p_upright: float = 0.7               # in-plane rotation within +-25 deg (else any)
    p_mirror: float = 0.25               # face-down (whole section mirrored)
    shrink: tuple = (0.88, 1.08)         # isotropic scale of the tissue relative to the atlas
    aniso: float = 0.06                  # +- anisotropic scale
    warp_um: tuple = (0.0, 250.0)        # coarse smooth distortion amplitude (heavy toward small)
    fine_warp_um: tuple = (0.0, 60.0)    # finer local distortion, per piece
    p_split_lr: float = 0.35             # cortex / brain split at the midline into hemispheres
    p_bulb_lr: float = 0.85              # left and right olfactory bulbs apart (sections with bulb)
    p_split_bulb: float = 0.75           # olfactory part comes off the cortex (where a section has both)
    p_olfactory_line: float = 0.8        # ... along cortex | bulb + peduncle (AON etc.), else bulb | rest
    p_drop_pieces: float = 0.25          # of split sections: only some pieces kept (isolated pieces)
    p_piece_mirror: float = 0.4
    min_island_px: int = 40              # a piece's islands smaller than this are dropped (crumbs)
    p_fragment: float = 0.12             # keep the part on one side of a random cut
    p_ventricles_open: float = 0.7
    p_holes: float = 0.4
    p_tears: float = 0.35
    p_fold: float = 0.2
    rim_amp: float = 0.7                 # bright cut edge: amplitude (x tissue level) ...
    rim_width_px: float = 2.5            # ... and its decay length (px)
    p_dim_interior: float = 0.0          # deep tissue dimmer than the edge (lab DAPI); v1: 0.6
    p_debris: float = 0.6
    p_bubble: float = 0.15
    # v2: each sample is a different animal - its brain is the atlas brain deformed (per-axis size, smooth 3-D
    # displacement); the truth stays the CCF point whose tissue is shown
    p_brain_var: float = 0.0
    brain_scale_sd: float = 0.04         # log per-axis size (AP, DV, ML) about the brain centre
    brain_warp_um: tuple = (0.0, 150.0)  # smooth 3-D displacement amplitude (sum of a few long waves)
    # v2: stain / modality: per-division and per-structure intensity gains, white matter bright or dark
    p_stain_var: float = 0.0
    stain_sd: float = 0.3
    p_wm_bright: float = 0.25            # fibre tracts brighter than grey matter (autofluorescence-like)
    # v2: tissue lost from the edge in chunks (torn cortex surface, frayed bulbs)
    p_edge_loss: float = 0.0
    edge_loss_px: tuple = (4.0, 24.0)
    extras: dict = field(default_factory=dict)


PRESETS = {
    "v0": {},
    # after the first look at the lab series: dim deep tissue, stronger / wider bright rim, more frontal sections
    "v1": {"p_dim_interior": 0.6, "rim_amp": 1.2, "rim_width_px": 4.0, "p_front": 0.4},
    # after the error breakdown (real in-plane pose / depth errors 3-4x synthetic): different brains, stain
    # variation, tissue lost at the edge
    "v2": {"p_dim_interior": 0.6, "rim_amp": 1.2, "rim_width_px": 4.0, "p_front": 0.4,
           "p_brain_var": 0.9, "p_stain_var": 0.7, "p_edge_loss": 0.45},
}


def config(preset: str = "v0", **kw) -> SynthConfig:
    c = SynthConfig(**PRESETS[preset])
    for k, v in kw.items():
        setattr(c, k, v)
    return c


# ------------------------------------------------------------------------------------------- helpers

def _smooth_noise(rng, h, w, cells, device):
    """Smooth random field in [-1, 1]-ish, `cells` control points across."""
    c = torch.from_numpy(rng.standard_normal((1, 1, cells + 1, cells + 1)).astype(np.float32)).to(device)
    return F.interpolate(c, size=(h, w), mode="bicubic", align_corners=True)[0, 0]


def _plane_basis(ml_tilt, dv_tilt):
    """In-plane unit axes (eu ~ +ML = screen right, ev ~ +DV = screen down) and normal, CCF [AP, DV, ML]."""
    a, b = math.radians(ml_tilt), math.radians(dv_tilt)
    rot_dv = np.array([[math.cos(a), 0, -math.sin(a)], [0, 1, 0], [math.sin(a), 0, math.cos(a)]])   # AP-ML
    rot_ml = np.array([[math.cos(b), -math.sin(b), 0], [math.sin(b), math.cos(b), 0], [0, 0, 1]])   # AP-DV
    r = rot_dv @ rot_ml
    eu, ev = r @ np.array([0, 0, 1.0]), r @ np.array([0, 1.0, 0])
    return eu, ev, np.cross(ev, eu)


def _blur(img, sigma):
    if sigma < 0.2:
        return img
    k = int(math.ceil(sigma * 3))
    x = torch.arange(-k, k + 1, device=img.device, dtype=img.dtype)
    g = torch.exp(-x ** 2 / (2 * sigma ** 2))
    g = g / g.sum()
    im = img[None, None]
    im = F.conv2d(F.pad(im, (k, k, 0, 0), mode="reflect"), g.view(1, 1, 1, -1))
    im = F.conv2d(F.pad(im, (0, 0, k, k), mode="reflect"), g.view(1, 1, -1, 1))
    return im[0, 0]


def _dist_inside(mask, max_px=8):
    """Approximate distance (px) from each tissue pixel to the tissue edge, capped (iterated erosion)."""
    m = mask.float()[None, None]
    d = torch.zeros_like(m)
    cur = m
    for _ in range(max_px):
        cur = -F.max_pool2d(-cur, 3, 1, 1)
        d = d + cur
    return d[0, 0]


# ------------------------------------------------------------------------------------------- generator

class SectionSynth:
    def __init__(self, atlas: Atlas, cfg: SynthConfig | None = None):
        self.atlas = atlas
        self.cfg = cfg or SynthConfig()
        n = self.cfg.size
        dev = atlas.device
        ys, xs = torch.meshgrid(torch.arange(n, device=dev, dtype=torch.float32) + 0.5,
                                torch.arange(n, device=dev, dtype=torch.float32) + 0.5, indexing="ij")
        self.pix = torch.stack([xs, ys], -1)                    # (H, W, 2) canvas pixel centres
        self._brain = None

    # ---- geometry
    def _draw_plane(self, rng):
        c = self.cfg
        if getattr(self, "_plane_override", None) is not None:    # a section of a synthetic series
            o = self._plane_override
            eu, ev, nrm = _plane_basis(o["ml_tilt"], o["dv_tilt"])
            return {"centre": np.asarray(o["centre"], float), "eu": eu, "ev": ev, "normal": nrm,
                    "ml_tilt": o["ml_tilt"], "dv_tilt": o["dv_tilt"]}
        if rng.random() < c.p_front:
            ap = rng.uniform(c.ap_range[0], 3000.0)
        else:
            ap = rng.uniform(*c.ap_range)
        sd = c.tilt_wide_sd_deg if rng.random() < c.p_tilt_wide else c.tilt_sd_deg
        t = lambda: float(np.clip(rng.normal(0, sd), -c.tilt_max_deg, c.tilt_max_deg))  # noqa: E731
        ml_tilt, dv_tilt = t(), t()
        eu, ev, nrm = _plane_basis(ml_tilt, dv_tilt)
        centre = np.array([ap, rng.uniform(3200, 4600), ML_MID_UM + rng.normal(0, 60)])
        return {"centre": centre, "eu": eu, "ev": ev, "normal": nrm, "ml_tilt": ml_tilt, "dv_tilt": dv_tilt}

    def _draw_section_frame(self, rng):
        """2x2 matrix A and offset t: section-plane um (u, v) -> canvas px, p = A @ (u, v) + t."""
        c = self.cfg
        theta = rng.uniform(-25, 25) if rng.random() < c.p_upright else rng.uniform(-180, 180)
        s = rng.uniform(*c.shrink)
        ax, ay = 1 + rng.uniform(-c.aniso, c.aniso), 1 + rng.uniform(-c.aniso, c.aniso)
        mirror = rng.random() < c.p_mirror
        th = math.radians(theta)
        rot = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
        m = np.diag([-1.0 if mirror else 1.0, 1.0])
        a = s / c.px_um * rot @ np.diag([ax, ay]) @ m
        t = np.array([c.size / 2, c.size / 2]) + rng.normal(0, c.size * 0.04, 2)
        return a, t, {"rotation_deg": theta, "scale": s, "aniso": (ax, ay), "mirrored": mirror}

    def _ccf_of(self, plane, a, t, pix):
        """CCF um (H, W, 3) of canvas pixels `pix` (H, W, 2) for section frame (a, t)."""
        dev = pix.device
        ainv = torch.tensor(np.linalg.inv(a), device=dev, dtype=torch.float32)
        uv = (pix - torch.tensor(t, device=dev, dtype=torch.float32)) @ ainv.T
        eu = torch.tensor(plane["eu"], device=dev, dtype=torch.float32)
        ev = torch.tensor(plane["ev"], device=dev, dtype=torch.float32)
        c0 = torch.tensor(plane["centre"], device=dev, dtype=torch.float32)
        q = c0 + uv[..., :1] * eu + uv[..., 1:] * ev
        return q if self._brain is None else self._brain_to_ccf(q)

    BRAIN_CENTRE = (6600.0, 4000.0, ML_MID_UM)

    def _draw_brain(self, rng):
        """This animal's brain vs the atlas: per-axis size and a few long 3-D waves of displacement. Returns
        None (the atlas brain) or a dict for _brain_to_ccf (animal point -> the CCF point it corresponds to)."""
        c = self.cfg
        if c.p_brain_var <= 0 or rng.random() >= c.p_brain_var:
            return None
        scale = np.exp(rng.normal(0, c.brain_scale_sd, 3))
        amp = c.brain_warp_um[0] + (c.brain_warp_um[1] - c.brain_warp_um[0]) * rng.uniform(0, 1) ** 1.5
        k = 6
        wl = rng.uniform(4000, 12000, k)                                  # wavelengths (um)
        dirs = rng.standard_normal((k, 3))
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        vec = rng.standard_normal((k, 3))
        vec *= amp / np.sqrt(k) / np.linalg.norm(vec, axis=1, keepdims=True).clip(1e-6)
        return {"scale": scale, "omega": dirs * (2 * np.pi / wl)[:, None], "phase": rng.uniform(0, 2 * np.pi, k),
                "vec": vec, "amp_um": float(amp)}

    def _brain_to_ccf(self, q):
        b = self._brain
        dev, dt = q.device, q.dtype
        cen = torch.tensor(self.BRAIN_CENTRE, device=dev, dtype=dt)
        x = cen + (q - cen) / torch.tensor(b["scale"], device=dev, dtype=dt)
        om = torch.tensor(b["omega"], device=dev, dtype=dt)
        ph = torch.tensor(b["phase"], device=dev, dtype=dt)
        vec = torch.tensor(b["vec"], device=dev, dtype=dt)
        return x + torch.cos(q @ om.T + ph) @ vec

    def _anchoring(self, plane, a, t):
        """Exact QuickNII anchoring of the canvas for an affine section frame (no distortion)."""
        n = float(self.cfg.size)

        def f(xy):
            uv = (np.asarray(xy, float) - t) @ np.linalg.inv(a).T
            return plane["centre"] + uv[:, :1] * plane["eu"] + uv[:, 1:] * plane["ev"]
        return G.anchoring_from_affine(f, n, n)

    # ---- one sample
    def sample(self, seed: int, min_tissue_px: int = 1500, plane: dict | None = None,
               brain_seed: int | None = None) -> dict:
        """A sample from `seed`; if too little tissue is left (a cut or a plane that misses the brain), the next
        attempt uses the sub-seed (seed, k), so results stay reproducible. `plane` = {centre (CCF um), ml_tilt,
        dv_tilt} fixes the cutting plane (series); everything else is still drawn from the seed. `brain_seed` fixes
        the animal (v2 brain variation), so all sections of a synthetic series come from one brain."""
        self._plane_override = plane
        self._brain_seed = brain_seed
        try:
            return self._sample_attempts(seed, min_tissue_px)
        finally:
            self._plane_override = None
            self._brain_seed = None
            self._brain = None

    def _sample_attempts(self, seed: int, min_tissue_px: int) -> dict:
        for k in range(20):
            s = self._sample(np.random.default_rng([seed, k]) if k else np.random.default_rng(seed), seed)
            if s["mask"].sum() >= min_tissue_px:
                s["meta"]["attempt"] = k
                return s
        return s

    def _sample(self, rng, seed: int) -> dict:
        c = self.cfg
        n = c.size
        dev = self.atlas.device
        plane = self._draw_plane(rng)
        a, t, frame = self._draw_section_frame(rng)
        if getattr(self, "_brain_seed", None) is not None:
            self._brain = self._draw_brain(np.random.default_rng([self._brain_seed, 77]))
        else:
            self._brain = self._draw_brain(rng)

        # mounting distortion (canvas frame, backward displacement in px): a coarse field shared by the section
        # and, per piece, its own coarse + fine field (pieces that came apart deform separately)
        amp = c.warp_um[1] * rng.uniform(0, 1) ** 1.5 / c.px_um          # most sections mildly warped
        disp = self._warp(rng, amp, (3, 7))

        cut = None
        if rng.random() < c.p_fragment:
            ang = rng.uniform(0, 2 * math.pi)       # keep the side beyond a line near the section's middle
            cut = (np.array([math.cos(ang), math.sin(ang)]), rng.uniform(-0.2, 0.15) * n)

        # pass 1: the unmoved section, to see what it contains and where each piece lies
        ccf0 = self._ccf_of(plane, a, t, self.pix + disp)
        _, lab0 = self.atlas.sample(ccf0)
        tissue0 = lab0 > 0
        # where the olfactory piece breaks off: mostly cortex vs the whole olfactory part, else at the bulb
        olf_line = rng.random() < c.p_olfactory_line
        bulb0 = torch.isin(lab0, self.atlas.olfactory_labels if olf_line else self.atlas.bulb_labels) & tissue0
        has_bulb = int((torch.isin(lab0, self.atlas.bulb_labels) & tissue0).sum()) > 200
        n_bulb, n_brain = int(bulb0.sum()), int((tissue0 & ~bulb0).sum())
        split_bulb = has_bulb and n_bulb > 200 and n_brain > 200 and rng.random() < c.p_split_bulb
        parts = ["bulb", "brain"] if split_bulb else [None]
        pieces = []
        for p in parts:
            # left and right bulbs are rarely joined on the slide; the cortex splits less often
            p_lr = c.p_bulb_lr if (p == "bulb" or (p is None and has_bulb)) else c.p_split_lr
            sides = ["right", "left"] if rng.random() < p_lr else [None]  # the animal's side
            pieces += [{"side": s, "part": p, "R": np.eye(2), "c": np.zeros(2), "d": np.zeros(2), "mirror": False}
                       for s in sides]
        for pc in pieces:
            pc["kind"] = "-".join(x for x in (pc["part"], pc["side"]) if x) or "whole"
        # piece regions, defined once and smoothly in the unmoved section (a real piece breaks along a line, not
        # along every small structure's label): bulb = the smoothed, filled bulb mask; side = the midline
        tissue_px = max(1, int(tissue0.sum()))
        bulb_sm = F.avg_pool2d(bulb0.float()[None, None], 9, 1, 4)[0, 0] > 0.5
        right0 = ccf0[..., 2] < ML_MID_UM
        for pc in pieces:
            r = torch.ones_like(tissue0)
            if pc["side"] is not None:
                r &= right0 if pc["side"] == "right" else ~right0
            if pc["part"] is not None:
                r &= bulb_sm if pc["part"] == "bulb" else ~bulb_sm
            pc["region"] = r
        small = [pc for pc in pieces if int((tissue0 & pc["region"]).sum()) < max(300, 0.06 * tissue_px)]
        if small and split_bulb:                       # a sliver: no bulb split; keep the bulbs' left/right choice
            pieces = [pc for pc in pieces if pc["part"] == "bulb"]
            for pc in pieces:
                pc["part"] = None
                pc["region"] = torch.ones_like(tissue0) if pc["side"] is None else \
                    (right0 if pc["side"] == "right" else ~right0)
                pc["kind"] = pc["side"] or "whole"
        if len(pieces) > 1 and rng.random() < c.p_drop_pieces:          # isolated piece(s): keep a random subset
            keep = rng.choice(len(pieces), int(rng.integers(1, len(pieces))), replace=False)
            pieces = [pieces[i] for i in sorted(keep)]
        moved = len(pieces) > 1 or pieces[0]["kind"] != "whole"
        for pc in pieces:
            m = tissue0 & pc["region"]
            pc["warp"] = self._warp(rng, amp * rng.uniform(0.3, 1.0), (3, 7)) + \
                self._warp(rng, c.fine_warp_um[1] * rng.uniform(0, 1) ** 2 / c.px_um, (10, 20))
            if m.sum() < 50:
                continue
            ys, xs = torch.nonzero(m, as_tuple=True)
            pc["c"] = np.array([xs.float().mean().item(), ys.float().mean().item()])
            if moved:
                rot = rng.uniform(-180, 180) if rng.random() < 0.4 else rng.normal(0, 20)
                th = math.radians(rot)
                r = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
                if rng.random() < c.p_piece_mirror:
                    r = r @ np.diag([-1.0, 1.0])
                    pc["mirror"] = True
                pc["R"] = r
                # apart: hemispheres sideways, bulbs forward of the brain (up in the canvas = dorsal-ish side)
                lr = {"right": -1, "left": 1, None: 0}[pc["side"]] * (-1 if frame["mirrored"] else 1)
                fb = {"bulb": -1, "brain": 0.3, None: 0}[pc["part"]]
                pc["d"] = np.array([lr * rng.uniform(0, 40), fb * rng.uniform(0, 60)]) + rng.normal(0, 25, 2)
                pc["rotation_deg"] = rot

        # pass 2: render each piece at its moved position and composite. Mounted pieces never overlap on the
        # glass: a piece that would touch one already placed (within a gap) slides away until it is clear.
        nissl = torch.zeros(n, n, device=dev)
        label = torch.zeros(n, n, device=dev)
        coords = torch.full((n, n, 3), float("nan"), device=dev)
        piece_map = torch.full((n, n), -1, device=dev, dtype=torch.int16)
        occupied = torch.zeros(n, n, dtype=torch.bool, device=dev)
        anchorings = []
        n_pixels_sum = 0
        k = -1
        for pc in pieces:
            m, nis, lab, ccf = self._render_piece(pc, plane, a, t, disp, cut)
            if m.sum() < 50:
                continue
            if occupied.any():
                gap = int(rng.integers(2, 9))
                occ = F.max_pool2d(occupied.float()[None, None], 2 * gap + 1, 1, gap)[0, 0] > 0
                if (m & occ).any():
                    shift = self._clear_shift(m, occ)
                    if shift is None:                              # no room: this piece is not on the slide
                        continue
                    pc["d"] = pc["d"] + np.array(shift, float)
                    m, nis, lab, ccf = self._render_piece(pc, plane, a, t, disp, cut)
                    m &= ~occ                                      # guard against a sub-pixel edge
            k += 1
            occupied |= m
            n_pixels_sum += int(m.sum().item())
            nissl = torch.where(m, nis, nissl)
            label = torch.where(m, lab, label)
            coords = torch.where(m[..., None], ccf, coords)
            piece_map = torch.where(m, torch.tensor(k, device=dev, dtype=torch.int16), piece_map)
            # the piece's overall affine: canvas p -> src = Rinv (p - c - d) + c -> section frame (a, t)
            a_full = pc["R"] @ a                                    # p = R (A uv + t - c) + c + d
            t_full = pc["R"] @ (t - pc["c"]) + pc["c"] + pc["d"]
            anchorings.append({"kind": pc["kind"], "anchoring": self._anchoring(plane, a_full, t_full).tolist(),
                               "mirrored": bool(frame["mirrored"] ^ pc["mirror"]),
                               "pixels": int(m.sum().item())})

        mask = piece_map >= 0
        overlap_px = n_pixels_sum - int(mask.sum().item())         # 0 by construction (checked by the tests)
        if len(anchorings) > 1 or anchorings and anchorings[0]["kind"] != "whole":
            piece_map = self._drop_crumbs(piece_map, c.min_island_px)
            mask = piece_map >= 0
        mask, nissl = self._damage(rng, mask, nissl, label)
        nissl = self._stain(rng, nissl, label)
        coords = torch.where(mask[..., None], coords, torch.full_like(coords, float("nan")))
        piece_map = torch.where(mask, piece_map, torch.full_like(piece_map, -1))
        img = self._render(rng, mask, nissl)
        return {"image": img.cpu().numpy(), "mask": mask.cpu().numpy(), "coords": coords.permute(2, 0, 1).cpu().numpy(),
                "piece": piece_map.cpu().numpy(),
                "meta": {"seed": seed, "px_um": c.px_um, "size": n, "plane": {k: (v.tolist() if isinstance(v, np.ndarray)
                                                                                   else v) for k, v in plane.items()},
                         "frame": frame, "warp_px": amp, "pieces": anchorings, "fragment": cut is not None,
                         "brain": None if self._brain is None else {"scale": self._brain["scale"].tolist(),
                                                                     "warp_um": self._brain["amp_um"]},
                         "overlap_px": overlap_px,
                         **G.plane_angles(self._anchoring(plane, a, t))}}     # the section's plane itself

    # ---- pieces and cuts
    def _render_piece(self, pc, plane, a, t, disp, cut):
        """A piece at its placement: tissue mask, Nissl, label and CCF um of each canvas pixel."""
        dev = self.atlas.device
        rinv = torch.tensor(np.linalg.inv(pc["R"]), device=dev, dtype=torch.float32)
        cc = torch.tensor(pc["c"], device=dev, dtype=torch.float32)
        dd = torch.tensor(pc["d"], device=dev, dtype=torch.float32)
        src = (self.pix - cc - dd) @ rinv.T + cc                   # canvas px before the piece moved
        src = src + self._interp(pc["warp"], src)                  # the piece's own deformation
        ccf = self._ccf_of(plane, a, t, src + self._interp(disp, src))
        nis, lab = self.atlas.sample(ccf)
        region = self._interp(pc["region"].float()[..., None].expand(-1, -1, 2), src)[..., 0] > 0.5
        m = (lab > 0) & region
        if cut is not None:
            m &= self._cut_side(src, cut)
        if pc["kind"] != "whole":     # no 1-2 px threads of tissue along a piece's break line
            mf = m.float()[None, None]
            mf = F.max_pool2d(-F.max_pool2d(-mf, 3, 1, 1), 3, 1, 1)
            m = m & (mf[0, 0] > 0.5)
        return m, nis, lab, ccf

    @staticmethod
    def _drop_crumbs(piece_map, min_px: int):
        """Remove islands of a piece smaller than min_px (specks a break line cut off)."""
        from scipy import ndimage as ndi
        pm = piece_map.cpu().numpy()
        for k in np.unique(pm[pm >= 0]):
            lab, nlab = ndi.label(pm == k)
            if nlab > 1:
                sizes = np.bincount(lab.ravel())
                small = np.nonzero(sizes < min_px)[0]
                small = small[small > 0]
                if len(small):
                    pm[np.isin(lab, small)] = -1
        return torch.from_numpy(pm).to(piece_map.device)

    @staticmethod
    def _shifted(m, dx: int, dy: int):
        """Mask moved by whole pixels (zero fill)."""
        n = m.shape[0]
        out = torch.zeros_like(m)
        xs0, xs1, xd0 = max(0, -dx), min(n, n - dx), max(0, dx)
        ys0, ys1, yd0 = max(0, -dy), min(n, n - dy), max(0, dy)
        if xs1 > xs0 and ys1 > ys0:
            out[yd0:yd0 + ys1 - ys0, xd0:xd0 + xs1 - xs0] = m[ys0:ys1, xs0:xs1]
        return out

    def _clear_shift(self, m, occ, keep_frac: float = 0.95):
        """The smallest whole-pixel move (dx, dy), searched outward from the direction away from the occupied
        area, that takes piece mask `m` clear of `occ` and keeps >= keep_frac of it on the canvas; None if none.
        (Moving a piece by whole pixels moves its rendering exactly.)"""
        area = m.sum().item()
        ys, xs = torch.nonzero(m, as_tuple=True)
        oy, ox = torch.nonzero(occ, as_tuple=True)
        v = np.array([xs.float().mean().item() - ox.float().mean().item(),
                      ys.float().mean().item() - oy.float().mean().item()])
        v = v / (np.linalg.norm(v) + 1e-9) if np.linalg.norm(v) > 1e-6 else np.array([1.0, 0.0])
        for dist in range(4, self.cfg.size // 2, 4):
            for ang in (0, 25, -25, 50, -50, 80, -80, 120, -120):
                th = math.radians(ang)
                d = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]]) @ v * dist
                dx, dy = int(round(d[0])), int(round(d[1]))
                ms = self._shifted(m, dx, dy)
                if ms.sum().item() >= keep_frac * area and not (ms & occ).any():
                    return dx, dy
        return None

    def _warp(self, rng, amp_px, cells_range):
        """A smooth random (H, W, 2) displacement field of about `amp_px` amplitude."""
        n = self.cfg.size
        dev = self.atlas.device
        if amp_px <= 0:
            return torch.zeros(n, n, 2, device=dev)
        cells = int(rng.integers(*cells_range))
        return torch.stack([_smooth_noise(rng, n, n, cells, dev), _smooth_noise(rng, n, n, cells, dev)], -1) * amp_px

    @staticmethod
    def _cut_side(src, cut):
        """Pixels (in the unmoved section's canvas frame) on the kept side of the cut line."""
        nrm, off = cut
        nrm_t = torch.tensor(nrm, device=src.device, dtype=torch.float32)
        return ((src - src.shape[0] / 2) @ nrm_t) > off

    @staticmethod
    def _interp(field_hw2, pts_hw2):
        """Bilinear lookup of a (H, W, 2) canvas field at canvas points (H, W, 2)."""
        n = field_hw2.shape[0]
        g = (pts_hw2 / n * 2 - 1)[None]
        f = field_hw2.permute(2, 0, 1)[None]
        return F.grid_sample(f, g, mode="bilinear", padding_mode="border", align_corners=False)[0].permute(1, 2, 0)

    # ---- damage
    def _damage(self, rng, mask, nissl, label):
        c = self.cfg
        n = c.size
        dev = mask.device
        if rng.random() < c.p_ventricles_open:
            vent = torch.isin(label, self.atlas.ventricle_labels)
            # tissue round the ventricles (septum, fimbria) often falls out too: grow the gap irregularly
            grow = int(rng.choice([0, 1, 2, 3, 5, 8], p=[0.25, 0.2, 0.2, 0.15, 0.12, 0.08]))
            if grow:
                big = F.max_pool2d(vent.float()[None, None], 2 * grow + 1, 1, grow)[0, 0] > 0
                ragged = _smooth_noise(rng, n, n, int(rng.integers(10, 30)), dev) > rng.uniform(-0.8, 0.3)
                vent = vent | (big & ragged)
            mask = mask & ~vent
        if rng.random() < c.p_holes:
            for _ in range(int(rng.integers(1, 5))):
                f = _smooth_noise(rng, n, n, int(rng.integers(8, 20)), dev)
                mask = mask & ~(f > rng.uniform(2.0, 2.8))
        if rng.random() < c.p_tears:
            for _ in range(int(rng.integers(1, 3))):
                f = _smooth_noise(rng, n, n, int(rng.integers(3, 7)), dev)
                lvl = rng.uniform(-0.5, 0.5)
                mask = mask & ~((f - lvl).abs() < rng.uniform(0.02, 0.06))
        if rng.random() < c.p_fold:
            f = _smooth_noise(rng, n, n, 3, dev)
            band = (f - rng.uniform(-0.4, 0.4)).abs() < rng.uniform(0.04, 0.12)
            nissl = torch.where(band & mask, nissl * rng.uniform(1.4, 1.9), nissl)
        if c.p_edge_loss > 0 and rng.random() < c.p_edge_loss:
            mask = self._edge_loss(rng, mask)
        return mask, nissl

    def _edge_loss(self, rng, mask):
        """Chunks of tissue lost from the edge inward (torn cortex surface, frayed bulbs): a band within ~depth
        of the edge, kept or lost by a smooth random field, then specks left behind are removed."""
        from scipy import ndimage as ndi
        c = self.cfg
        n = c.size
        dev = mask.device
        depth = rng.uniform(*c.edge_loss_px)
        inner = _blur(mask.float(), depth / 2)
        near = mask & (inner < rng.uniform(0.6, 0.85))
        f = _smooth_noise(rng, n, n, int(rng.integers(4, 14)), dev)
        lose = near & (f > rng.uniform(0.0, 0.9))
        m = (mask & ~lose).cpu().numpy()
        m = ndi.binary_opening(m, iterations=1) & m
        lab, k = ndi.label(m)
        if k > 1:
            sizes = np.bincount(lab.ravel())
            sizes[0] = 0
            m = np.isin(lab, np.nonzero(sizes >= max(c.min_island_px, 0.02 * sizes.max()))[0])
        return torch.from_numpy(m).to(dev) & mask

    def _stain(self, rng, nissl, label):
        """Stain / modality variation: per-division and per-structure gains on the cell-density signal, and white
        matter that may be bright (autofluorescence, myelin stains) instead of dark."""
        c = self.cfg
        if c.p_stain_var <= 0 or rng.random() >= c.p_stain_var:
            return nissl
        dev = nissl.device
        n_grp = len(self.atlas.groups) + 1
        g_grp = torch.tensor(np.exp(rng.normal(0, c.stain_sd, n_grp)), device=dev, dtype=torch.float32)
        g_lab = torch.tensor(np.exp(rng.normal(0, c.stain_sd / 3, len(self.atlas.label_ids))), device=dev,
                             dtype=torch.float32)
        li = label.long().clamp(0, len(self.atlas.label_ids) - 1)
        gain = g_grp[self.atlas.group_of_label[li]] * g_lab[li]
        out = nissl * gain
        if rng.random() < c.p_wm_bright:
            wm = self.atlas.group_of_label[li] == len(self.atlas.groups)        # fibre tracts
            out = torch.where(wm, out + rng.uniform(0.4, 1.0) * float(nissl.max().clamp(min=1e-3)), out)
        return out

    # ---- appearance
    def _render(self, rng, mask, nissl):
        c = self.cfg
        n = c.size
        dev = mask.device
        # DAPI at 4x: a fairly even tissue level plus a compressed cell-density term (dense layers must not
        # blow out as they do in raw Nissl)
        nis = nissl.clamp(0, 1.5)
        nis = nis / (nis + rng.uniform(0.4, 1.0))
        x = rng.uniform(0.2, 0.5) + rng.uniform(0.5, 1.2) * nis ** rng.uniform(0.7, 1.3)
        x = x * (1 + rng.uniform(0.05, 0.2) * torch.randn(n, n, device=dev))            # nuclear grain
        rim_w = rng.uniform(0.8, c.rim_width_px)
        d = _dist_inside(mask)
        x = x + rng.uniform(0.0, c.rim_amp) * torch.exp(-d / rim_w) * mask              # bright cut edge
        if rng.random() < c.p_dim_interior:      # 4x widefield DAPI: deep tissue much dimmer than the edge
            depth = _blur(mask.float(), rng.uniform(6, 16))                              # ~0.5 at the edge, 1 deep
            k = rng.uniform(0.2, 0.7)
            x = x * (1 - k * ((depth - 0.5) * 2).clamp(0, 1))
        x = x * mask
        x = x * (1 + 0.3 * _smooth_noise(rng, n, n, int(rng.integers(2, 5)), dev) * rng.uniform(0, 1))
        # stitched-tile vignetting: the lab's 4x field is 3.53 x 2.59 mm (acquisition.json), either way round
        px, py = 3533.0 / c.px_um * rng.uniform(0.95, 1.05), 2588.0 / c.px_um * rng.uniform(0.95, 1.05)
        if rng.random() < 0.5:
            px, py = py, px
        ox, oy = rng.uniform(0, px), rng.uniform(0, py)
        yy, xx = torch.meshgrid(torch.arange(n, device=dev, dtype=torch.float32),
                                torch.arange(n, device=dev, dtype=torch.float32), indexing="ij")
        fx = ((xx + ox) % px) / px - 0.5
        fy = ((yy + oy) % py) / py - 0.5
        x = x * (1 - rng.uniform(0, 0.35) * (fx ** 2 + fy ** 2) * 2)
        bg = rng.uniform(0.0, 0.04) * (1 + 0.3 * _smooth_noise(rng, n, n, 3, dev))
        x = x + bg
        if rng.random() < c.p_debris:
            ys_t, xs_t = torch.nonzero(mask, as_tuple=True)
            for _ in range(int(rng.integers(1, 5))):                                      # small bright specks
                if len(xs_t) and rng.random() < 0.6:                                      # mostly on / by tissue
                    j = int(rng.integers(len(xs_t)))
                    cx, cy = xs_t[j].item() + rng.normal(0, 8), ys_t[j].item() + rng.normal(0, 8)
                else:
                    cx, cy = rng.uniform(0, n, 2)
                r = rng.uniform(0.7, 3.0) if rng.random() < 0.85 else rng.uniform(6, 15)
                amp_d = rng.uniform(0.5, 1.5) if r < 4 else rng.uniform(0.1, 0.4)
                x = x + amp_d * torch.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * r ** 2))
            for _ in range(int(rng.integers(0, 3))):                                      # hairs / fibres
                x = x + self._fibre(rng, xx, yy, n)
        if rng.random() < c.p_bubble:
            cx, cy = rng.uniform(0, n, 2)
            r = rng.uniform(10, 60)
            rr = torch.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
            x = x * torch.where(rr < r, torch.tensor(rng.uniform(0.6, 0.9), device=dev), torch.tensor(1.0, device=dev))
            x = x + 0.4 * torch.exp(-(rr - r) ** 2 / 2.0)
        x = _blur(x, rng.uniform(0.3, 1.3))
        x = x.clamp(min=0)
        peak = rng.uniform(200, 3000)                                                     # photons at x = 1
        x = torch.poisson(x * peak) / peak + rng.uniform(0.002, 0.02) * torch.randn(n, n, device=dev)
        # display range as the lab's viewer sets it: black from the background, white from the tissue
        lo = torch.quantile(x[~mask][::7], 0.5) if (~mask).any() else x.min()
        hi = torch.quantile(x[mask][::3], rng.uniform(0.98, 0.998)) if mask.sum() > 10 else x.max()
        x = ((x - lo) / (hi - lo + 1e-6)).clamp(0, 1)
        return x

    @staticmethod
    def _fibre(rng, xx, yy, n):
        """A thin bright curved fibre / hair (sum of points along a curve)."""
        p0 = rng.uniform(0, n, 2)
        ang = rng.uniform(0, 2 * math.pi)
        L = rng.uniform(8, 60)
        curv = rng.uniform(-0.08, 0.08)
        w2 = 2 * rng.uniform(0.5, 1.2) ** 2
        s = np.linspace(0, L, max(4, int(L)))
        a = ang + curv * s
        pts = p0 + np.column_stack([np.cumsum(np.cos(a)), np.cumsum(np.sin(a))]) * (L / len(s))
        x0, x1 = int(max(0, pts[:, 0].min() - 4)), int(min(n, pts[:, 0].max() + 5))
        y0, y1 = int(max(0, pts[:, 1].min() - 4)), int(min(n, pts[:, 1].max() + 5))
        out = torch.zeros_like(xx)
        if x1 <= x0 or y1 <= y0:
            return out
        sx, sy = xx[y0:y1, x0:x1], yy[y0:y1, x0:x1]
        acc = torch.zeros_like(sx)
        for px, py in pts:
            acc = torch.maximum(acc, torch.exp(-((sx - px) ** 2 + (sy - py) ** 2) / w2))
        out[y0:y1, x0:x1] = acc * rng.uniform(0.5, 1.3)
        return out
