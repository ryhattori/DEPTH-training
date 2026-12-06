"""Weight averaging (SWA-style) of checkpoints from one training run: the parameters of the given checkpoints are
averaged into one model (no batch norm in CoordNet - GroupNorm / LayerNorm only - so nothing to re-estimate).
A fixed recipe (e.g. every saved step from 20k on), not chosen by test score.

    python tools/average_ckpts.py --ckpt run/step_20000.pt run/step_30000.pt ... --out run/swa.pt
"""
from __future__ import annotations

import argparse

import torch


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cks = [torch.load(c, map_location="cpu", weights_only=False) for c in a.ckpt]
    avg = {}
    for k, v in cks[0]["model"].items():
        if v.is_floating_point():
            avg[k] = sum(c["model"][k].double() for c in cks).div(len(cks)).to(v.dtype)
        else:
            avg[k] = v
    out = {k: v for k, v in cks[0].items() if k not in ("model", "step", "eval")}     # backbone, in_chans, ...
    out.update({"model": avg, "step": [c.get("step") for c in cks], "averaged": a.ckpt})
    torch.save(out, a.out)
    print("averaged", len(cks), "checkpoints ->", a.out)


if __name__ == "__main__":
    main()
