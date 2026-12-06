"""A tissue head on the registration network itself (one network, one pass): the coordinate network is frozen; a small
head reads its decoder features (stride 4) and the canvas image (25 um/px) and predicts tissue at canvas resolution.
Trained on the author's corrected outlines of the lab series, canvases made exactly as the package makes them.

    python tools/train_tissue_head.py --ckpt runs/curve_d3t_rim/swa.pt --folder .../lab_folder --annot .../qc/annot
           --holdout s003 ... --out runs/tissue_head
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "package"))
from secreg.model import CoordNet  # noqa: E402
from secreg_infer import place as P  # noqa: E402


class TissueHead(nn.Module):
    """ch: channels of the image-resolution convs; down: they run at canvas / down (the output is upsampled)."""

    def __init__(self, dec=128, ch=32, down=1):
        super().__init__()
        self.down = down
        self.up = nn.Sequential(nn.Conv2d(dec, max(ch, 16) + 16, 3, padding=1), nn.GELU())
        self.sharp = nn.Sequential(nn.Conv2d(max(ch, 16) + 17, ch, 3, padding=1), nn.GELU(), nn.Conv2d(ch, ch, 3, padding=1),
                                   nn.GELU(), nn.Conv2d(ch, 1, 3, padding=1))

    def forward(self, y, x):
        xs = F.avg_pool2d(x, self.down) if self.down > 1 else x
        u = F.interpolate(self.up(y), size=xs.shape[-2:], mode="bilinear", align_corners=False)
        o = self.sharp(torch.cat([u, xs], 1))
        return F.interpolate(o, size=x.shape[-2:], mode="bilinear", align_corners=False) if self.down > 1 else o


def decoder_features(net, x):
    """The coordinate network's decoder output at stride 4 (before its head)."""
    feats = net.enc(x)
    feats = [feats[i] for i in net.idx]
    top = net.lat[-1](feats[-1]) + net.ctx(feats[-1].mean((2, 3)))[..., None, None]
    y = net.smooth[-1](top)
    for i in range(len(feats) - 2, -1, -1):
        y = F.interpolate(y, size=feats[i].shape[-2:], mode="bilinear", align_corners=False)
        y = net.smooth[i](y + net.lat[i](feats[i]))
    return y


def canvases(folder, annot, ids, um_per_px):
    """(id, canvas x (normalised as the package does), true mask on the canvas, automatic canvas mask)."""
    index = {r["id"]: r for r in json.loads((annot / "index.json").read_text())}
    out = []
    for i in ids:
        r = index[i]
        raw = P.load_grey(folder / r["file"])
        h, w = raw.shape
        g = P.to_fluor(raw)
        canvas, cmask, M = P.to_canvas(g, um_per_px)
        hi = np.percentile(canvas[cmask], 99.5) if cmask.any() else max(canvas.max(), 1e-6)
        x = ((np.clip(canvas / (hi + 1e-6), 0, 1) - 0.25) / 0.25).astype(np.float32)
        tm = np.asarray(Image.open(annot / "corrected" / f"{i}.png")) > 127                # display resolution
        sx, sy = w / tm.shape[1], h / tm.shape[0]
        ys, xs = np.mgrid[0:P.SIZE, 0:P.SIZE]
        Minv = np.linalg.inv(M)
        px = (xs.ravel() + 0.5) * Minv[0, 0] + Minv[0, 2]
        py = (ys.ravel() + 0.5) * Minv[1, 1] + Minv[1, 2]
        di = np.clip((py / sy).astype(int), 0, tm.shape[0] - 1)
        dj = np.clip((px / sx).astype(int), 0, tm.shape[1] - 1)
        inside = (px >= 0) & (px < w) & (py >= 0) & (py < h)
        t = (tm[di, dj] & inside).reshape(P.SIZE, P.SIZE)
        out.append((i, x, t.astype(np.float32), cmask))
    return out


def scores(pred, true, um=P.PX_UM):
    iou = (pred & true).sum() / max(1, (pred | true).sum())
    bp, bt = pred & ~ndi.binary_erosion(pred), true & ~ndi.binary_erosion(true)
    if not bp.any() or not bt.any():
        return float(iou), float("nan")
    return float(iou), float((ndi.distance_transform_edt(~bt)[bp].mean() + ndi.distance_transform_edt(~bp)[bt].mean()) / 2 * um)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--folder", required=True)
    ap.add_argument("--annot", required=True)
    ap.add_argument("--holdout", nargs="*", default=[])
    ap.add_argument("--out", required=True)
    ap.add_argument("--um-per-px", type=float, default=1.689)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--ch", type=int, default=32)
    ap.add_argument("--down", type=int, default=1)
    a = ap.parse_args()
    dev = torch.device("cuda")
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    net = CoordNet(ck["backbone"], pretrained=False).to(dev).eval()
    net.load_state_dict(ck["model"])
    for p in net.parameters():
        p.requires_grad_(False)
    annot = Path(a.annot)
    ids = sorted(p.stem for p in (annot / "corrected").glob("*.png"))
    tr = canvases(Path(a.folder), annot, [i for i in ids if i not in a.holdout], a.um_per_px)
    te = canvases(Path(a.folder), annot, [i for i in a.holdout if i in ids], a.um_per_px)
    print(f"train {len(tr)}, held out {len(te)}", flush=True)
    with torch.no_grad():
        feat = {}
        for t in tr + te:
            x = torch.from_numpy(t[1])[None, None].to(dev)
            for k in range(4):
                for fl in (False, True):
                    xv = torch.rot90(x, k, (-2, -1))
                    xv = torch.flip(xv, (-1,)) if fl else xv
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        feat[(t[0], k, fl)] = (decoder_features(net, xv).float(), xv)
    head = TissueHead(ch=a.ch, down=a.down).to(dev)
    opt = torch.optim.AdamW(head.parameters(), lr=2e-3, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * s / a.steps)))
    rng = np.random.default_rng(0)

    def evaluate():
        head.eval()
        r_h, r_a = [], []
        with torch.no_grad():
            for t in te:
                y, x = feat[(t[0], 0, False)]
                p = torch.sigmoid(head(y, x))[0, 0].cpu().numpy() > 0.5
                tm = t[2] > 0.5
                r_h.append(scores(p, tm))
                r_a.append(scores(t[3], tm))
        head.train()
        return np.mean(r_h, 0), np.mean(r_a, 0)

    for step in range(a.steps + 1):
        b = [tr[rng.integers(len(tr))] for _ in range(6)]
        ys, xs, ts = [], [], []
        for t in b:
            k, fl = int(rng.integers(4)), bool(rng.random() < 0.5)
            y, x = feat[(t[0], k, fl)]
            tt = torch.rot90(torch.from_numpy(t[2])[None, None], k, (-2, -1))
            tt = torch.flip(tt, (-1,)) if fl else tt
            ys.append(y)
            xs.append(x)
            ts.append(tt)
        y, x, tt = torch.cat(ys), torch.cat(xs), torch.cat(ts).to(dev)
        lg = head(y, x)
        pr = torch.sigmoid(lg)
        loss = F.binary_cross_entropy_with_logits(lg, tt) + 1 - (2 * (pr * tt).sum() + 1) / (pr.sum() + tt.sum() + 1)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step % 500 == 0 and te:
            h, au = evaluate()
            print(f"step {step} loss {loss.item():.4f} | held-out (canvas, 25 um) IoU head {h[0]:.4f} vs automatic {au[0]:.4f} | "
                  f"edge distance head {h[1]:.1f} um vs automatic {au[1]:.1f} um", flush=True)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    torch.save({"head": head.state_dict(), "base": a.ckpt, "ch": a.ch, "down": a.down}, Path(a.out) / "tissue_head.pt")
    print("saved")


if __name__ == "__main__":
    main()
