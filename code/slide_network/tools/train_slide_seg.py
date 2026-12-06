"""Train the slide model (secreg/slide_model.py) on synthetic slides laid out on the fly from the series cache
(tools/make_slide_cache.py).

    python tools/train_slide_seg.py --cache F:/.../data/slide_series_v0 --out runs/slide_v0 --steps 30000

Validation: fixed synthetic slides from the validation brains (900000+), scored as sections found exactly, false
joins and missed joins (slide_model.score). No real slide is used here.
"""
from __future__ import annotations

import argparse
import json
import math
import pickle
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage as ndi
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from secreg import slide_model as M  # noqa: E402
from secreg import slides as SL  # noqa: E402


def load_series(paths) -> list:
    out = []
    for p in paths:
        with open(p, "rb") as f:
            out += [s["sections"] for s in pickle.load(f) if len(s["sections"]) >= 3]
    return out


def augment(rng, img, sec):
    """Pixel size off by up to +-15 % (an overview's um/px is not exact), 90-degree turns and flips, contrast and
    gamma on the raw image (before normalising, as a real slide's levels vary)."""
    s = math.exp(rng.uniform(math.log(0.85), math.log(1.15)))
    if abs(s - 1) > 0.02:
        img = ndi.zoom(img, s, order=1)
        sec = ndi.zoom(sec, s, order=0)
    k = int(rng.integers(4))
    img, sec = np.rot90(img, k), np.rot90(sec, k)
    if rng.random() < 0.5:
        img, sec = img[:, ::-1], sec[:, ::-1]
    img = np.clip(img, 0, None) ** rng.uniform(0.7, 1.4)
    return np.ascontiguousarray(img), np.ascontiguousarray(sec)


class Slides(Dataset):
    """Each worker holds one cache shard at a time (all of them would not fit once per worker) and moves to
    another random shard every `per_shard` slides."""

    def __init__(self, files: list, crop: int, length: int, seed: int = 0, per_shard: int = 40, layout: dict = None):
        self.files, self.crop, self.length, self.seed, self.per = files, crop, length, seed, per_shard
        self.layout = layout or {}
        self.series, self.used = None, 0

    def __len__(self):
        return self.length

    def __getitem__(self, i):
        rng = np.random.default_rng([self.seed, i, random.getrandbits(32)])
        if self.series is None or self.used >= self.per:
            self.series = load_series([self.files[int(rng.integers(len(self.files)))]])
            self.used = 0
        self.used += 1
        secs = self.series[int(rng.integers(len(self.series)))]
        h = int(rng.integers(self.crop, int(self.crop * 1.4)))
        w = int(rng.integers(self.crop, int(self.crop * 2.2)))
        sl = SL.compose(rng, secs, h, w, **self.layout)
        img, sec = augment(rng, sl["image"], sl["section"])
        # renumber after zoom (ids stay ids) and crop
        H, W = sec.shape
        r0 = int(rng.integers(0, max(1, H - self.crop + 1)))
        c0 = int(rng.integers(0, max(1, W - self.crop + 1)))
        tg = M.targets(sec)                                          # centres of whole sections, before the crop
        sl_ = (slice(r0, r0 + self.crop), slice(c0, c0 + self.crop))
        x = SL.normalise(img)[sl_]
        pad = [(0, self.crop - x.shape[0]), (0, self.crop - x.shape[1])]
        f = lambda a, v=0: np.pad(a, pad, constant_values=v)        # noqa: E731
        return (torch.from_numpy(f(x, 0.0))[None], torch.from_numpy(f(tg["tissue"][sl_], False)),
                torch.from_numpy(f(tg["heat"][sl_], 0.0)),
                torch.from_numpy(np.stack([f(tg["offset"][j][sl_], 0.0) for j in range(2)])),
                torch.from_numpy(f(np.ones(tg["tissue"][sl_].shape, bool), False)))


def load_real(folder, part: str) -> list:
    """Real lab slides with the author's grouping truth (tools/real_slide_targets.py) of one part ('tuning' or
    'held-out'): [(name, image (normalised), section map, ignore)]."""
    info = json.loads((Path(folder) / "real_slides.json").read_text())
    out = []
    for name, m in info.items():
        if m["part"] == part:
            d = np.load(Path(folder) / f"{name}.npz")
            out.append((name, d["image"].astype(np.float32), d["section"].astype(np.int16), d["ignore"]))
    return out


class RealSlides(Dataset):
    """Crops of the real tuning slides: pixel size +-15 %, 90-degree turns and flips, brightness and contrast."""

    def __init__(self, slides: list, crop: int, length: int):
        self.slides, self.crop, self.length = slides, crop, length

    def __len__(self):
        return self.length

    def __getitem__(self, i):
        rng = np.random.default_rng([i, random.getrandbits(32)])
        _, x, sec, ign = self.slides[int(rng.integers(len(self.slides)))]
        s = math.exp(rng.uniform(math.log(0.85), math.log(1.15)))
        if abs(s - 1) > 0.02:
            x, sec = ndi.zoom(x, s, order=1), ndi.zoom(sec, s, order=0)
            ign = ndi.zoom(ign.astype(np.uint8), s, order=0).astype(bool)
        k = int(rng.integers(4))
        x, sec, ign = np.rot90(x, k), np.rot90(sec, k), np.rot90(ign, k)
        if rng.random() < 0.5:
            x, sec, ign = x[:, ::-1], sec[:, ::-1], ign[:, ::-1]
        x = np.clip(x * rng.uniform(0.75, 1.3) + rng.normal(0, 0.03), -0.5, 3.0)
        tg = M.targets(np.ascontiguousarray(sec))
        H, W = sec.shape
        r0 = int(rng.integers(0, max(1, H - self.crop + 1)))
        c0 = int(rng.integers(0, max(1, W - self.crop + 1)))
        sl_ = (slice(r0, r0 + self.crop), slice(c0, c0 + self.crop))
        xc = np.ascontiguousarray(x[sl_], np.float32)
        pad = [(0, self.crop - xc.shape[0]), (0, self.crop - xc.shape[1])]
        f = lambda a, v=0: np.pad(np.ascontiguousarray(a), pad, constant_values=v)    # noqa: E731
        return (torch.from_numpy(f(xc, 0.0))[None], torch.from_numpy(f(tg["tissue"][sl_], False)),
                torch.from_numpy(f(tg["heat"][sl_], 0.0)),
                torch.from_numpy(np.stack([f(tg["offset"][j][sl_], 0.0) for j in range(2)])),
                torch.from_numpy(f(~ign[sl_], False)))


class Mixed(Dataset):
    """Each item a real crop with probability p_real, else a synthetic slide."""

    def __init__(self, synth: Dataset, real: Dataset | None, p_real: float, length: int):
        self.synth, self.real, self.p, self.length = synth, real, p_real, length

    def __len__(self):
        return self.length

    def __getitem__(self, i):
        for attempt in range(5):                 # a sample that fails (slide_v1 lost a run at step 22000 to one bad
            try:                                 # np.unique in a worker) is redrawn, not the end of the run
                if self.real is not None and random.random() < self.p:
                    return self.real[i]
                return self.synth[i]
            except Exception as e:
                if attempt == 4:
                    raise
                print(f"sample {i} failed ({type(e).__name__}: {e}); drawing another", file=sys.stderr, flush=True)


def val_slides(series: list, n: int, seed: int = 12345, layout: dict = None) -> list:
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        secs = series[i % len(series)]
        sl = SL.compose(rng, secs, int(rng.integers(700, 1000)), int(rng.integers(1400, 2800)), **(layout or {}))
        out.append((SL.normalise(sl["image"]), sl["section"]))
    return out


@torch.no_grad()
def evaluate(model, slides: list, device) -> dict:
    model.eval()
    tot = {}
    for item in slides:
        x, sec = item[-3:-1] if len(item) == 4 else item
        h, w = x.shape
        H, W = (h + 31) // 32 * 32, (w + 31) // 32 * 32
        xt = torch.from_numpy(np.pad(x, ((0, H - h), (0, W - w))))[None, None].to(device)
        with torch.autocast(device.type, dtype=torch.bfloat16):
            pred = model(xt)[0, :, :h, :w].float().cpu().numpy()
        pm = M.instances(pred)
        if len(item) == 4:                                       # a real slide: unsure / overlapping truth unscored
            pm[item[3]] = -1
        s = M.score(pm, sec)
        for k, v in s.items():
            tot[k] = tot.get(k, 0) + v
    model.train()
    tot["exact_frac"] = tot["exact"] / max(tot["true"], 1)
    return tot


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--crop", type=int, default=768)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--val-every", type=int, default=2000)
    ap.add_argument("--n-val", type=int, default=40)
    ap.add_argument("--init", default=None, help="start from these weights (fine-tuning)")
    ap.add_argument("--real", default=None, help="real slides (tools/real_slide_targets.py): train on the tuning "
                                                 "part, score the held-out part")
    ap.add_argument("--p-real", type=float, default=0.5)
    ap.add_argument("--p-touch", type=float, default=0.0, help="v8 layout: share of sections pushed into contact "
                    "with their left neighbour (slides.layout)")
    ap.add_argument("--p-pack-up", type=float, default=0.0, help="v8 layout: share pushed up towards the row above")
    ap.add_argument("--start-step", type=int, default=0, help="resume a run: --init its checkpoint of this step; "
                                                               "the schedule picks up there (Adam's moments restart)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(Path(a.cache).glob("series_*.pkl"))
    train = [p for p in files if int(p.stem.split("_")[1]) < 900000]
    val = load_series([p for p in files if int(p.stem.split("_")[1]) >= 900000])
    print(f"train shards {len(train)}, val series {len(val)}", flush=True)
    lay = {"p_touch": a.p_touch, "p_pack_up": a.p_pack_up}
    vs = val_slides(val, a.n_val, layout=lay)
    tune = load_real(a.real, "tuning") if a.real else []
    held = load_real(a.real, "held-out") if a.real else []
    print(f"real tuning slides {len(tune)}, held-out {len(held)}", flush=True)
    dev = torch.device("cuda")
    model = M.SlideNet().to(dev).to(memory_format=torch.channels_last)
    if a.init:
        model.load_state_dict(torch.load(a.init, map_location=dev))
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.steps, pct_start=0.05)
    n = a.steps * a.batch
    ds = Mixed(Slides(train, a.crop, n, layout=lay), RealSlides(tune, a.crop, n) if tune else None, a.p_real, n)
    dl = DataLoader(ds, batch_size=a.batch, num_workers=a.workers, persistent_workers=True, prefetch_factor=4)
    t0, step, hist = time.time(), a.start_step, []
    if a.start_step:
        for _ in range(a.start_step):
            sched.step()
        if (out / "val.json").exists():
            hist = [v for v in json.loads((out / "val.json").read_text()) if v["step"] <= a.start_step]
    run = {}
    for x, tis, heat, off, valid in dl:
        x, tis, heat, off, valid = (v.to(dev, non_blocking=True) for v in (x, tis, heat, off, valid))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = model(x.to(memory_format=torch.channels_last))
        L = M.loss(pred.float(), tis, heat, off, valid)
        opt.zero_grad(set_to_none=True)
        L["total"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        sched.step()
        step += 1
        for k, v in L.items():
            run[k] = run.get(k, 0.0) * 0.98 + float(v.detach()) * 0.02
        if step % 100 == 0:
            print(f"step {step} " + " ".join(f"{k} {v:.4f}" for k, v in run.items()) +
                  f" {(time.time() - t0) / (step - a.start_step):.2f} s/step", flush=True)
        if step % a.val_every == 0 or step == a.steps:
            v = evaluate(model, vs, dev)
            v["step"] = step
            if held:                                             # never trained on
                v["real_held_out"] = evaluate(model, held, dev)
                v["real_tuning"] = evaluate(model, tune, dev)    # trained on: fit, not a test
            hist.append(v)
            print("VAL", json.dumps(v), flush=True)
            torch.save(model.state_dict(), out / f"step_{step}.pt")
            (out / "val.json").write_text(json.dumps(hist, indent=1))
        if step >= a.steps:
            break
    torch.save(model.state_dict(), out / "final.pt")
    print("done", flush=True)


if __name__ == "__main__":
    main()
