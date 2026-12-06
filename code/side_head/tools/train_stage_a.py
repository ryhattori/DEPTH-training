"""Train Stage A (coordinate-map network) on cached synthetic sections + Allen real sections.

    python tools/train_stage_a.py --backbone convnext_tiny --synth F:/.../data/synth_v0 \
        --allen F:/.../data/allen_canvas --out F:/.../runs/a0_convnext_tiny --steps 20000
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from secreg import evaluate as EV  # noqa: E402
from secreg import samples as SM  # noqa: E402
from secreg.model import CoordNet, laplace_loss  # noqa: E402


# ------------------------------------------------------------------------------------------- data

class Pool:
    """A set of canvas samples held in (pinned) CPU memory."""

    def __init__(self, shard_paths, clean_atlas=None, max_outside: float = 0.15):
        d = SM.load_shards(shard_paths)
        co = SM.canonical_face_up(d["coords"])
        self.keep = np.arange(len(d["meta"]))
        if clean_atlas is not None:          # real labels: drop specks, drop mis-registered sections (allen_clean)
            from secreg.allen_clean import clean
            keep, self.outside, _ = clean(co, d["tissue"], clean_atlas, max_outside=max_outside)
            self.keep = np.nonzero(keep)[0]
            print(f"  cleaned: kept {len(self.keep)} / {len(keep)} sections (max outside {max_outside})", flush=True)
        self.image = torch.from_numpy(d["image"])
        self.coords = torch.from_numpy(co)
        self.tissue = torch.from_numpy(d["tissue"])
        self.meta = [d["meta"][i] for i in self.keep]
        self.n = len(self.keep)

    def batch(self, idx, device):
        idx = torch.as_tensor(self.keep[np.asarray(idx)])
        return (self.image[idx].to(device, non_blocking=True), self.coords[idx].to(device, non_blocking=True),
                self.tissue[idx].to(device, non_blocking=True))


def augment(img_u8, co_i16, ti_u8, gen: torch.Generator, p_scale=0.5, p_invert=0.15):
    """GPU batch augmentation. Geometric ops are exact for the stride-4 targets."""
    dev = img_u8.device
    B = img_u8.shape[0]
    x = img_u8.float()[:, None] / 255.0                                    # (B, 1, 512, 512)
    valid = (co_i16[:, 0] != SM.INVALID)
    co = torch.where(valid[:, None], co_i16.float(), torch.zeros_like(co_i16, dtype=torch.float32))
    ti = ti_u8.float()[:, None] / 255.0
    r = lambda *s: torch.rand(*s, generator=gen, device=dev)                # noqa: E731
    # 90-degree turns and mirror (exact)
    k = int(torch.randint(0, 4, (1,), generator=gen, device=dev))
    flip = bool(r(1) < 0.5)

    def geo(t):
        t = torch.rot90(t, k, dims=(-2, -1))
        return torch.flip(t, dims=(-1,)) if flip else t
    x, co, ti, vf = geo(x), geo(co), geo(ti), geo(valid[:, None].float())
    if flip:     # a mirror image is read face-up too: reflect ML (turns keep the handedness)
        co = torch.cat([co[:, :2], 2 * SM.ML_MID_UM - co[:, 2:]], 1)
    # scale about the canvas centre (+ shift in whole cells): bilinear on coordinate maps, masked
    s = torch.exp((r(B) * 2 - 1) * math.log(1.25))
    s = torch.where(r(B) < p_scale, s, torch.ones_like(s))
    sh = (torch.randint(-16, 17, (B, 2), generator=gen, device=dev).float() * SM.STRIDE) / (SM.SIZE / 2)
    theta = torch.zeros(B, 2, 3, device=dev)
    theta[:, 0, 0] = 1 / s
    theta[:, 1, 1] = 1 / s
    theta[:, :, 2] = -sh / s[:, None]
    gi = F.affine_grid(theta, (B, 1, SM.SIZE, SM.SIZE), align_corners=False)
    gc = F.affine_grid(theta, (B, 1, SM.SIZE // SM.STRIDE, SM.SIZE // SM.STRIDE), align_corners=False)
    x = F.grid_sample(x, gi, mode="bilinear", padding_mode="zeros", align_corners=False)
    num = F.grid_sample(co * vf, gc, mode="bilinear", padding_mode="zeros", align_corners=False)
    den = F.grid_sample(vf, gc, mode="bilinear", padding_mode="zeros", align_corners=False)
    ti = F.grid_sample(ti, gc, mode="bilinear", padding_mode="zeros", align_corners=False)
    valid = den[:, 0] > 0.999
    co = num / den.clamp(min=1e-6)
    # intensity
    g = torch.exp((r(B, 1, 1, 1) * 2 - 1) * math.log(1.7))
    x = x.clamp(0, 1) ** g
    x = x * (0.7 + 0.6 * r(B, 1, 1, 1)) + 0.05 * (r(B, 1, 1, 1) - 0.5)
    blur = r(B) < 0.3
    if blur.any():
        xb = F.avg_pool2d(x[blur], 3, 1, 1)
        x[blur] = xb
    x = x + (0.06 * r(B, 1, 1, 1)) * torch.randn(x.shape, generator=gen, device=dev)
    inv = r(B) < p_invert
    x[inv] = 1 - x[inv]
    x = x.clamp(0, 1)
    return (x - 0.25) / 0.25, co, valid, ti[:, 0]


def augment_region(img_u8, co_i16, ti_u8, sec_i8, flip_i8, gen: torch.Generator, p_invert=0.15):
    """Region canvases: exact turns / mirror (labels follow; the face-up target reflects ML on a mirror, which keeps
    every relative flip), intensity as augment(); no rescaling (the section labels are integers)."""
    dev = img_u8.device
    B = img_u8.shape[0]
    x = img_u8.float()[:, None] / 255.0
    valid = (co_i16[:, 0] != SM.INVALID)
    co = torch.where(valid[:, None], co_i16.float(), torch.zeros_like(co_i16, dtype=torch.float32))
    ti = ti_u8.float() / 255.0
    sec, fl = sec_i8.long(), flip_i8.long()
    r = lambda *s: torch.rand(*s, generator=gen, device=dev)                # noqa: E731
    k = int(torch.randint(0, 4, (1,), generator=gen, device=dev))
    flip = bool(r(1) < 0.5)

    def geo(t):
        t = torch.rot90(t, k, dims=(-2, -1))
        return torch.flip(t, dims=(-1,)) if flip else t
    x, co, ti, valid, sec, fl = geo(x), geo(co), geo(ti), geo(valid), geo(sec), geo(fl)
    if flip:
        co = torch.cat([co[:, :2], 2 * SM.ML_MID_UM - co[:, 2:]], 1)
    g = torch.exp((r(B, 1, 1, 1) * 2 - 1) * math.log(1.7))
    x = x.clamp(0, 1) ** g
    x = x * (0.7 + 0.6 * r(B, 1, 1, 1)) + 0.05 * (r(B, 1, 1, 1) - 0.5)
    x = x + (0.06 * r(B, 1, 1, 1)) * torch.randn(x.shape, generator=gen, device=dev)
    inv = r(B) < p_invert
    x[inv] = 1 - x[inv]
    return (x.clamp(0, 1) - 0.25) / 0.25, co, valid, ti, sec, fl


def group_loss(embed, sec, valid, dv=0.5, dd=1.5):
    """Discriminative embedding loss (De Brabandere et al. 2017) over the labelled cells of each canvas: cells within
    dv of their section's mean, section means at least 2 dd apart."""
    pull, push, reg, n = 0.0, 0.0, 0.0, 0
    for b in range(embed.shape[0]):
        lab = torch.where(valid[b], sec[b], torch.full_like(sec[b], -1))
        ids = torch.unique(lab[lab >= 0])
        if len(ids) < 1:
            continue
        e = embed[b].flatten(1)                                                 # (E, h*w)
        lf = lab.flatten()
        mus = []
        for i in ids:
            ei = e[:, lf == i]
            mu = ei.mean(1, keepdim=True)
            pull = pull + F.relu((ei - mu).norm(dim=0) - dv).pow(2).mean()
            mus.append(mu[:, 0])
        mus = torch.stack(mus)
        if len(mus) > 1:
            dm = torch.cdist(mus, mus)
            off = ~torch.eye(len(mus), dtype=torch.bool, device=mus.device)
            push = push + F.relu(2 * dd - dm[off]).pow(2).mean()
        reg = reg + mus.norm(dim=1).mean()
        n += 1
    n = max(n, 1)
    return pull / n + push / n + 0.001 * reg / n


@torch.no_grad()
def evaluate_region(model, val, device, same_um=1.5, pairs=4000, seed=0):
    """Fixed region canvases: pairwise section agreement of cells (same if embeddings within same_um), as accuracy
    over random same-section and different-section cell pairs; flipped-piece accuracy by class where decidable."""
    model.eval()
    g = np.random.default_rng(seed)
    acc_same, acc_diff, f_pos, f_neg = [], [], [], []
    for (img, co, ti, sec, fl) in val:
        x = (img.float()[None, None] / 255.0 - 0.25) / 0.25
        with torch.autocast("cuda", dtype=torch.bfloat16):
            p = model(x.contiguous(memory_format=torch.channels_last))
        e = p["embed"][0].flatten(1).T.float()
        s_ = sec.long().flatten()
        lab = torch.nonzero(s_ >= 0)[:, 0]
        if len(lab) < 10:
            continue
        i = lab[torch.as_tensor(g.integers(0, len(lab), pairs), device=device)]
        j = lab[torch.as_tensor(g.integers(0, len(lab), pairs), device=device)]
        same = s_[i] == s_[j]
        pred = (e[i] - e[j]).norm(dim=1) < same_um
        if same.any():
            acc_same.append(float(pred[same].float().mean()))
        if (~same).any():
            acc_diff.append(float((~pred[~same]).float().mean()))
        f = fl.long().flatten()
        pf = p["flip"][0].flatten() > 0
        if (f == 1).any():
            f_pos.append(float(pf[f == 1].float().mean()))
        if (f == 0).any():
            f_neg.append(float((~pf[f == 0]).float().mean()))
    model.train()
    m = lambda v: round(float(np.mean(v)), 4) if v else None                 # noqa: E731
    return {"pair_same": m(acc_same), "pair_diff": m(acc_diff), "flip_recall": m(f_pos), "flip_specificity": m(f_neg),
            "n": len(val)}


# ------------------------------------------------------------------------------------------- eval

@torch.no_grad()
def evaluate(model, pool: Pool, device, max_n=600, bs=32):
    model.eval()
    rows = []
    n = min(max_n, pool.n)
    for i in range(0, n, bs):
        idx = list(range(i, min(n, i + bs)))
        img, co, ti = pool.batch(idx, device)
        x = (img.float()[:, None] / 255.0 - 0.25) / 0.25
        with torch.autocast("cuda", dtype=torch.bfloat16):
            p = model(x.contiguous(memory_format=torch.channels_last))
        pc, pb, pt = p["ccf"].cpu().numpy(), p["log_b"].cpu().numpy(), p["tissue"].cpu().numpy()
        co = co.cpu().numpy()
        for j in range(len(idx)):
            v = co[j, 0] != SM.INVALID
            rows.append(EV.section_errors({"ccf": pc[j], "log_b": pb[j], "tissue": pt[j]}, co[j].astype(float), v,
                                          pieces=len(pool.meta[idx[j]].get("pieces", [1])) > 1))
    model.train()
    return EV.summarise(rows)


# ------------------------------------------------------------------------------------------- main

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="convnext_tiny")
    ap.add_argument("--synth", required=True, nargs="+", help="one or more synthetic cache folders")
    ap.add_argument("--allen", required=True)
    ap.add_argument("--init", default=None, help="start from this checkpoint's weights")
    ap.add_argument("--region-weight", type=float, default=0.0,
                    help="> 0: an auxiliary head predicts the coarse atlas region of every cell (secreg/regions.py), "
                         "cross-entropy on labelled cells with this weight (needs --atlas)")
    ap.add_argument("--start-step", type=int, default=0,
                    help="continue the schedule from this step (a branch from a run's step_N.pt via --init): the cosine "
                         "goes on from here, after a short re-warm-up (--rewarm) for the fresh optimizer")
    ap.add_argument("--rewarm", type=int, default=500, help="re-warm-up steps when --start-step > 0")
    ap.add_argument("--backbone-weights", default=None,
                    help="encoder start weights (timm state dict file, e.g. DINOv3 via tools/convert_dinov3.py)")
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--bs", type=int, default=24)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--p-allen", type=float, default=0.25)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--keep-every", action="store_true", help="also keep a checkpoint at every evaluation (step_N.pt)")
    ap.add_argument("--max-synth-shards", type=int, default=1000)
    ap.add_argument("--max-allen-shards", type=int, default=100000,
                    help="use only this many Allen train shards (whole data sets are spread over shards)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--real-aug", action="store_true",
                    help="damage / mounting augmentation of the real (Allen) samples (secreg/real_aug.py)")
    ap.add_argument("--atlas", default=None, help="atlas folder, for the olfactory split of --real-aug")
    ap.add_argument("--real-aug-p", type=float, default=0.7, help="share of real samples --real-aug alters")
    ap.add_argument("--real-aug-frontal", action="store_true",
                    help="--real-aug splits also break off the cortex cap (frontal-style pieces)")
    ap.add_argument("--real-aug-bulb", action="store_true",
                    help="--real-aug: more olfactory splits, lone bulbs (30 %%), bulbs broken across (30 %%)")
    ap.add_argument("--real-aug-touch", type=float, default=0.0,
                    help="--real-aug: share of split mounts whose pieces are pushed together until they touch")
    ap.add_argument("--real-aug-lab", type=float, default=0.0,
                    help="--real-aug: share of samples with lab-slide artefacts (bubbles, strands, blobs, dust, rims)")
    ap.add_argument("--real-aug-lab-kinds", nargs="+", default=["bubble", "strand", "blob", "film", "rim"],
                    help="which lab-slide artefacts --real-aug-lab draws from")
    ap.add_argument("--real-aug-flatten", type=float, default=0.0,
                    help="--real-aug: share of split pieces flattened along their own DV axis (loose caps on glass)")
    ap.add_argument("--allen-bulb-p", type=float, default=0.0,
                    help="share of Allen draws taken from bulb-rich sections (CCF AP < 2.0 mm)")
    ap.add_argument("--allen-back-p", type=float, default=0.0,
                    help="share of Allen draws taken from posterior sections (CCF AP > 10.0 mm: cerebellum / brainstem)")
    ap.add_argument("--allen-front-p", type=float, default=0.0,
                    help="share of Allen draws taken from sections in front of 3.5 mm (CCF AP)")
    ap.add_argument("--region-p", type=float, default=0.0,
                    help="share of each batch that is a region canvas (2-3 neighbouring frontal Allen sections, "
                         "secreg/region_compose.py); > 0 adds the section-identity and flip heads (needs --real-aug)")
    ap.add_argument("--group-weight", type=float, default=1.0)
    ap.add_argument("--ml-abs", action="store_true",
                    help="ML as distance from the midline + a side logit (secreg.model ml_abs); side BCE beyond 100 um")
    ap.add_argument("--side-weight", type=float, default=0.5)
    ap.add_argument("--side-only", action="store_true",
                    help="train only an auxiliary side head (side_aux) on the frozen network: the coordinates do not "
                         "change; loss = side BCE beyond 100 um from the midline")
    ap.add_argument("--region-close-p", type=float, default=0.0,
                    help="share of region canvases from series cut at <= 120 um (the lab's ~100-um spacing)")
    ap.add_argument("--region-adjacent", action="store_true", help="region canvases: consecutive sections only")
    ap.add_argument("--flip-weight", type=float, default=0.5)
    ap.add_argument("--flip-pos-weight", type=float, default=1.0,
                    help="weight of the rare 'flipped' cells in the flip BCE (~6 % of labelled cells)")
    ap.add_argument("--prefetch", type=int, default=2, help="batches prepared ahead in a background thread (0 = off)")
    ap.add_argument("--clean-allen", type=float, default=None,
                    help="clean the Allen labels (needs --atlas): drop specks, drop sections with more than this "
                         "share of labelled cells outside the brain (secreg/allen_clean.py)")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(a), indent=1))
    dev = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    synth = Pool([p for s in a.synth for p in sorted(Path(s).glob("train_*.npz"))[:a.max_synth_shards]])
    synth_val = Pool(sorted(Path(a.synth[-1]).glob("val_*.npz")))          # the newest generator's val set
    catlas = None
    if a.clean_allen is not None or a.real_aug:
        from secreg.synth import Atlas
        catlas = Atlas(a.atlas, device="cuda") if a.atlas else None
    ck = dict(clean_atlas=catlas, max_outside=a.clean_allen) if a.clean_allen is not None else {}
    allen = Pool(sorted(Path(a.allen).glob("allen_train_*.npz"))[:a.max_allen_shards], **ck)
    allen_val = Pool(sorted(Path(a.allen).glob("allen_val_*.npz")), **ck)
    print(f"synth {synth.n}  synth_val {synth_val.n}  allen {allen.n}  allen_val {allen_val.n}", flush=True)

    n_reg = 0
    if a.region_weight > 0:
        from secreg.regions import N_REGIONS, region_volume
        n_reg = N_REGIONS
        reg_vol = torch.from_numpy(region_volume(a.atlas).astype(np.int64)).to(dev)     # (AP, DV, ML) classes
        reg_shape = torch.tensor(reg_vol.shape, device=dev)

        def region_target(ccf_t):       # (B, 3, h, w) um -> (B, h, w) region class (0 outside the volume)
            idx = torch.floor(ccf_t / 25.0).long().permute(0, 2, 3, 1)
            inside = ((idx >= 0) & (idx < reg_shape)).all(-1)
            idx = torch.minimum(torch.clamp(idx, min=0), reg_shape - 1)
            return torch.where(inside, reg_vol[idx[..., 0], idx[..., 1], idx[..., 2]], torch.zeros_like(idx[..., 0]))
    n_group = 8 if a.region_p > 0 else 0
    model = CoordNet(a.backbone, pretrained=a.init is None, weights=None if a.init else a.backbone_weights,
                     n_regions=n_reg, n_group=n_group, ml_abs=a.ml_abs, side_aux=a.side_only)
    if a.init:
        sd = torch.load(a.init, map_location="cpu", weights_only=False)["model"]
        new_heads = ("group.",) * bool(n_group and not any(k.startswith("group.") for k in sd)) +             ("side.",) * bool((a.ml_abs or a.side_only) and not any(k.startswith("side.") for k in sd)) +             ("ml_abs_flag",) * bool(a.ml_abs and "ml_abs_flag" not in sd)
        if new_heads:
            missing = model.load_state_dict(sd, strict=False).missing_keys
            assert all(k.startswith(new_heads) for k in missing), missing
            print("initialised from", a.init, "(new group head)", flush=True)
        else:
            model.load_state_dict(sd)
            print("initialised from", a.init, flush=True)
    model = model.to(dev).to(memory_format=torch.channels_last)
    n_par = sum(p.numel() for p in model.parameters()) / 1e6
    if a.side_only:                     # everything frozen but the side head
        for n_, p_ in model.named_parameters():
            p_.requires_grad_(n_.startswith("side."))
    enc_p = [p_ for p_ in model.enc.parameters() if p_.requires_grad]
    enc_ids = {id(p) for p in enc_p}
    dec_p = [p for p in model.parameters() if id(p) not in enc_ids and p.requires_grad]
    opt = torch.optim.AdamW([g for g in ({"params": enc_p, "lr": a.lr * 0.5}, {"params": dec_p, "lr": a.lr}) if g["params"]],
                            weight_decay=0.05)
    warm = a.warmup
    s0 = a.start_step

    def lr_factor(i):                   # i: optimiser steps taken in this process; the schedule step is s0 + i
        st = s0 + i
        w = min(1.0, (st + 1) / warm) if s0 == 0 else min(1.0, (i + 1) / max(1, a.rewarm))
        return w * 0.5 * (1 + math.cos(math.pi * min(1.0, st / a.steps)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)
    if a.init and s0 > 0:
        ck0 = torch.load(a.init, map_location="cpu", weights_only=False)
        if "opt" in ck0:                # optimiser state too, when the checkpoint has it (then no jolt at all)
            opt.load_state_dict(ck0["opt"])
            print("optimiser state restored", flush=True)
        print(f"branching at step {s0}", flush=True)
    gen = torch.Generator(device=dev)
    gen.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    real_aug = None
    if a.real_aug:
        from secreg.real_aug import RealAug, RealAugConfig
        kinds = ((("midline", 0.4), ("olfactory", 0.2), ("cortex", 0.25), ("line", 0.15)) if a.real_aug_frontal
                 else RealAugConfig.split_kinds)
        extra = {}
        if a.real_aug_bulb:
            kinds = (("midline", 0.3), ("olfactory", 0.35), ("cortex", 0.2), ("line", 0.15))
            extra = dict(p_lone_bulb=0.3, p_partial_bulb=0.3)
        extra["p_touch"] = a.real_aug_touch
        extra["p_flatten"] = a.real_aug_flatten
        extra["p_lab"] = a.real_aug_lab
        extra["lab_kinds"] = tuple(a.real_aug_lab_kinds)
        real_aug = RealAug(catlas, RealAugConfig(p_any=a.real_aug_p, split_kinds=kinds, **extra), device="cuda")
    region_groups, region_val = None, []
    if a.region_p > 0:
        assert real_aug is not None, "--region-p needs --real-aug"
        from dataclasses import replace
        from secreg.real_aug import RealAug
        from secreg.region_compose import compose, group_spacing, neighbour_groups, pick_neighbours
        # region canvases are about pieces: most sections split (the coordinate batches keep the recipe's rates)
        region_aug = RealAug(catlas, replace(real_aug.cfg, p_any=0.95, p_split=0.8), device="cuda")
        region_groups = neighbour_groups(allen.meta)
        region_spacing = group_spacing(allen.meta, region_groups)
        vgroups = neighbour_groups(allen_val.meta)
        vspacing = group_spacing(allen_val.meta, vgroups)
        pkw = dict(close_p=a.region_close_p, adjacent_only=a.region_adjacent)
        vr = np.random.default_rng(12345)
        tries = 0
        while len(region_val) < 150 and vgroups and tries < 2000:
            tries += 1
            c = compose(allen_val, pick_neighbours(vgroups, vr, int(vr.integers(2, 4)), vspacing, **pkw), region_aug,
                        vr, dev)
            if c is not None:
                region_val.append(c)
        print(f"region model: {len(region_groups)} train series ({int((region_spacing <= 120).sum())} cut at <= 120 um), "
              f"{len(region_val)} fixed val canvases", flush=True)
    log = (out / "log.jsonl").open("a")
    print(f"{a.backbone}: {n_par:.1f} M parameters", flush=True)
    t0, best = time.time(), float("inf")
    front = np.array([i for i, m in enumerate(allen.meta) if m.get("ap_um", 1e9) < 3500.0])
    bulb = np.array([i for i, m in enumerate(allen.meta) if m.get("ap_um", 1e9) < 2000.0])
    back = np.array([i for i, m in enumerate(allen.meta) if m.get("ap_um", -1) > 10000.0])
    if a.allen_front_p > 0 or a.allen_bulb_p > 0 or a.allen_back_p > 0:
        print(f"  posterior Allen sections (AP > 10 mm): {len(back)}", flush=True)
        print(f"  frontal Allen sections (AP < 3.5 mm): {len(front)}; bulb-rich (< 2.0 mm): {len(bulb)}", flush=True)

    n_region = int(round(a.bs * a.region_p)) if a.region_p > 0 else 0
    bs_main = a.bs - n_region

    def make_batch():
        n_allen = int(rng.binomial(bs_main, a.p_allen))
        bi = [synth.batch(rng.integers(0, synth.n, bs_main - n_allen), dev)]
        if n_allen:
            ia = rng.integers(0, allen.n, n_allen)
            u = rng.random(n_allen)
            if a.allen_front_p > 0 and len(front):
                fr = u < a.allen_front_p
                ia[fr] = rng.choice(front, int(fr.sum()))
            if a.allen_bulb_p > 0 and len(bulb):
                bl = (u >= a.allen_front_p) & (u < a.allen_front_p + a.allen_bulb_p)
                ia[bl] = rng.choice(bulb, int(bl.sum()))
            if a.allen_back_p > 0 and len(back):
                lo = a.allen_front_p + a.allen_bulb_p
                bk = (u >= lo) & (u < lo + a.allen_back_p)
                ia[bk] = rng.choice(back, int(bk.sum()))
            ab = allen.batch(ia, dev)
            if real_aug is not None:
                ab = tuple(torch.stack(z) for z in zip(*(real_aug(ab[0][j], ab[1][j], ab[2][j], rng)
                                                         for j in range(n_allen))))
            bi.append(ab)
        base = tuple(torch.cat([b[i] for b in bi]) for i in range(3))
        if region_groups is None:
            return base
        rs = []
        while len(rs) < n_region:
            c = compose(allen, pick_neighbours(region_groups, rng, int(rng.integers(2, 4)), region_spacing, **pkw),
                        region_aug, rng, dev)
            if c is not None:
                rs.append(c)
        return base + tuple(torch.stack(z) for z in zip(*rs))

    batches = None
    if a.prefetch > 0:     # batches (with the real-data augmentation) made on a side stream while the model trains
        import queue
        import threading
        q = queue.Queue(maxsize=a.prefetch)
        side = torch.cuda.Stream()

        def producer():
            with torch.cuda.stream(side):
                for _ in range(a.start_step, a.steps + 1):
                    b = make_batch()
                    ev = torch.cuda.Event()
                    ev.record(side)
                    q.put((b, ev))
        threading.Thread(target=producer, daemon=True).start()

        def batches():
            b, ev = q.get()
            torch.cuda.current_stream().wait_event(ev)
            for t in b:
                t.record_stream(torch.cuda.current_stream())
            return b
    for step in range(a.start_step, a.steps + 1):
        bt = batches() if batches else make_batch()
        img, co, ti = bt[:3]
        x, ccf_t, valid, ti_t = augment(img, co, ti, gen)
        if n_region:
            xr, cr, vr_, tr, sec_t, flip_t = augment_region(*bt[3:], gen)
            x, ccf_t, valid, ti_t = torch.cat([x, xr]), torch.cat([ccf_t, cr]), torch.cat([valid, vr_]), torch.cat([ti_t, tr])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = model(x.contiguous(memory_format=torch.channels_last))
        loss, parts = laplace_loss(pred, ccf_t, valid, ti_t)
        if a.side_only:
            loss = loss * 0.0                   # frozen network: only the side head learns
        if a.ml_abs or a.side_only:
            dml = ccf_t[:, 2] - SM.ML_MID_UM
            sm = valid & (dml.abs() > 100.0)
            l_side = (F.binary_cross_entropy_with_logits(pred["side"][sm], (dml[sm] > 0).float()) if sm.any()
                      else pred["side"].sum() * 0.0)
            loss = loss + a.side_weight * l_side
            parts = {**parts, "side_bce": l_side.detach(),
                     "side_acc": ((pred["side"][sm] > 0) == (dml[sm] > 0)).float().mean().detach() if sm.any()
                     else torch.tensor(0.0)}
        if n_region:
            er, fr = pred["embed"][-n_region:], pred["flip"][-n_region:]
            vreg = valid[-n_region:] & (sec_t >= 0)
            l_grp = group_loss(er, sec_t, vreg)
            fm = vreg & (flip_t >= 0)
            l_flip = (F.binary_cross_entropy_with_logits(fr[fm], flip_t[fm].float(),
                                                         pos_weight=torch.tensor(a.flip_pos_weight, device=dev))
                      if fm.any()
                      else fr.sum() * 0.0)
            loss = loss + a.group_weight * l_grp + a.flip_weight * l_flip
            parts = {**parts, "group": l_grp.detach() if torch.is_tensor(l_grp) else torch.tensor(l_grp),
                     "flip_bce": l_flip.detach()}
        if n_reg:
            rt = region_target(ccf_t)
            ce = F.cross_entropy(pred["region"], rt, reduction="none")
            l_reg = (ce * valid.float()).sum() / valid.float().sum().clamp(min=1)
            loss = loss + a.region_weight * l_reg
            parts = {**parts, "region_ce": l_reg.detach()}
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()
        if step % 100 == 0:
            el = time.time() - t0
            rec = {"step": step, "loss": float(loss.detach()), **{k: float(v) for k, v in parts.items()},
                   "img_per_s": (step - a.start_step + 1) * a.bs / max(el, 1e-6), "elapsed_h": el / 3600}
            print(json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n")
            log.flush()
        if step > a.start_step and (step % a.eval_every == 0 or step == a.steps):
            ev = {"step": step, "synth_val": evaluate(model, synth_val, dev), "allen_val": evaluate(model, allen_val, dev)}
            if n_region:
                ev["region_val"] = evaluate_region(model, region_val, dev)
            print("EVAL", json.dumps(ev), flush=True)
            log.write(json.dumps(ev) + "\n")
            log.flush()
            score = ev["synth_val"].get("plane_med", 1e9) + ev["allen_val"].get("plane_med", 1e9)
            ck = {"model": model.state_dict(), "backbone": a.backbone, "step": step, "eval": ev, "n_regions": n_reg,
                  "n_group": n_group, "ml_abs": a.ml_abs, "side_aux": a.side_only}
            torch.save({**ck, "opt": opt.state_dict()}, out / "last.pt")   # resumable
            if a.keep_every:
                torch.save(ck, out / f"step_{step}.pt")
            if score < best:
                best = score
                torch.save(ck, out / "best.pt")
    print("done", flush=True)


if __name__ == "__main__":
    main()
