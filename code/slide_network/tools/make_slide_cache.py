"""Pre-render synthetic series for the slide model (secreg/slides.py): each brain's sections as tissue signal +
piece map, cropped. Slides are laid out from them on the fly while training.

    python tools/make_slide_cache.py --atlas F:/.../data/atlas --out F:/.../data/slide_series_v0 --start 0 --count 2000

Brains 0-899999 are for training, 900000 and up for validation (secreg.slides.render_series seeds).
"""
from __future__ import annotations

import argparse
import pickle
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from secreg import slides as SL  # noqa: E402
from secreg import synth as S  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--atlas", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--count", type=int, required=True)
    ap.add_argument("--per-shard", type=int, default=25)
    ap.add_argument("--preset", default="v3")
    ap.add_argument("--p-upright", type=float, default=0.85)
    ap.add_argument("--size", type=int, default=640, help="section canvas px (pieces that come apart need room)")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    gen = SL.TissueSynth(S.Atlas(a.atlas, device=a.device), S.config(a.preset, p_upright=a.p_upright, size=a.size))
    t0, n = time.time(), 0
    for s0 in range(a.start, a.start + a.count, a.per_shard):
        p = out / f"series_{s0:06d}.pkl"
        if p.exists():
            continue
        shard = []
        for b in range(s0, min(s0 + a.per_shard, a.start + a.count)):
            secs = SL.render_series(gen, b)
            shard.append({"brain": b, "sections": secs})
            n += len(secs)
        tmp = p.with_suffix(".tmp")
        with open(tmp, "wb") as f:
            pickle.dump(shard, f, protocol=pickle.HIGHEST_PROTOCOL)
        tmp.replace(p)
        print(f"{p.name}: {sum(len(s['sections']) for s in shard)} sections, "
              f"{(time.time() - t0) / max(n, 1) * 1000:.0f} ms/section", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
