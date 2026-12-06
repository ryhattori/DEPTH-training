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
    ap.add_argument("--allen-front-p", type=float, default=0.0,
                    help="share of Allen draws taken from sections in front of 3.5 mm (CCF AP)")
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

    model = CoordNet(a.backbone, pretrained=a.init is None, weights=None if a.init else a.backbone_weights)
    if a.init:
        model.load_state_dict(torch.load(a.init, map_location="cpu", weights_only=False)["model"])
        print("initialised from", a.init, flush=True)
    model = model.to(dev).to(memory_format=torch.channels_last)
    n_par = sum(p.numel() for p in model.parameters()) / 1e6
    enc_p = list(model.enc.parameters())
    enc_ids = {id(p) for p in enc_p}
    dec_p = [p for p in model.parameters() if id(p) not in enc_ids]
    opt = torch.optim.AdamW([{"params": enc_p, "lr": a.lr * 0.5}, {"params": dec_p, "lr": a.lr}],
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
    log = (out / "log.jsonl").open("a")
    print(f"{a.backbone}: {n_par:.1f} M parameters", flush=True)
    t0, best = time.time(), float("inf")
    front = np.array([i for i, m in enumerate(allen.meta) if m.get("ap_um", 1e9) < 3500.0])
    bulb = np.array([i for i, m in enumerate(allen.meta) if m.get("ap_um", 1e9) < 2000.0])
    if a.allen_front_p > 0 or a.allen_bulb_p > 0:
        print(f"  frontal Allen sections (AP < 3.5 mm): {len(front)}; bulb-rich (< 2.0 mm): {len(bulb)}", flush=True)

    def make_batch():
        n_allen = int(rng.binomial(a.bs, a.p_allen))
        bi = [synth.batch(rng.integers(0, synth.n, a.bs - n_allen), dev)]
        if n_allen:
            ia = rng.integers(0, allen.n, n_allen)
            u = rng.random(n_allen)
            if a.allen_front_p > 0 and len(front):
                fr = u < a.allen_front_p
                ia[fr] = rng.choice(front, int(fr.sum()))
            if a.allen_bulb_p > 0 and len(bulb):
                bl = (u >= a.allen_front_p) & (u < a.allen_front_p + a.allen_bulb_p)
                ia[bl] = rng.choice(bulb, int(bl.sum()))
            ab = allen.batch(ia, dev)
            if real_aug is not None:
                ab = tuple(torch.stack(z) for z in zip(*(real_aug(ab[0][j], ab[1][j], ab[2][j], rng)
                                                         for j in range(n_allen))))
            bi.append(ab)
        return tuple(torch.cat([b[i] for b in bi]) for i in range(3))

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
        img, co, ti = batches() if batches else make_batch()
        x, ccf_t, valid, ti_t = augment(img, co, ti, gen)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = model(x.contiguous(memory_format=torch.channels_last))
        loss, parts = laplace_loss(pred, ccf_t, valid, ti_t)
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
            print("EVAL", json.dumps(ev), flush=True)
            log.write(json.dumps(ev) + "\n")
            log.flush()
            score = ev["synth_val"].get("plane_med", 1e9) + ev["allen_val"].get("plane_med", 1e9)
            ck = {"model": model.state_dict(), "backbone": a.backbone, "step": step, "eval": ev}
            torch.save({**ck, "opt": opt.state_dict()}, out / "last.pt")   # resumable
            if a.keep_every:
                torch.save(ck, out / f"step_{step}.pt")
            if score < best:
                best = score
                torch.save(ck, out / "best.pt")
    print("done", flush=True)


if __name__ == "__main__":
    main()
