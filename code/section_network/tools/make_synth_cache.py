"""Pre-generate synthetic sections into shards (generation is slower than training).

    python tools/make_synth_cache.py --atlas F:/.../data/atlas --out F:/.../data/synth_v0 --split train \
        --start 0 --count 20000 --device cuda

Seeds: train uses seeds [1_000_000 + i], val [9_000_000 + i], so the splits never share a sample.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from secreg import samples as SM  # noqa: E402
from secreg import synth as S  # noqa: E402

SEED_BASE = {"train": 1_000_000, "val": 9_000_000}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--atlas", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", choices=list(SEED_BASE), required=True)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--count", type=int, required=True)
    ap.add_argument("--per-shard", type=int, default=1000)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--preset", default="v0", choices=list(S.PRESETS))
    a = ap.parse_args()
    atlas = S.Atlas(a.atlas, device=a.device)
    gen = S.SectionSynth(atlas, S.config(a.preset))
    assert a.start % a.per_shard == 0
    w = SM.ShardWriter(a.out, f"{a.split}", a.per_shard)
    w.k = a.start // a.per_shard
    t0 = time.time()
    for i in range(a.start, a.start + a.count):
        s = gen.sample(SEED_BASE[a.split] + i)
        co, ti = SM.cells_from_pixels(s["coords"], s["mask"])
        img = np.round(s["image"] * 255).astype(np.uint8)
        m = s["meta"]
        meta = {"seed": m["seed"], "ap_um": m["ap_um"], "ml_tilt_deg": m["ml_tilt_deg"],
                "dv_tilt_deg": m["dv_tilt_deg"], "pieces": [{"kind": p["kind"], "mirrored": p["mirrored"],
                                                              "anchoring": p["anchoring"]} for p in m["pieces"]],
                "fragment": m["fragment"], "kind": "synth"}
        w.add(img, co, ti, meta)
        if (i - a.start + 1) % 500 == 0:
            el = time.time() - t0
            print(f"{i - a.start + 1}/{a.count}  {el / (i - a.start + 1) * 1000:.0f} ms/sample", flush=True)
    w.flush()
    print("done", flush=True)


if __name__ == "__main__":
    main()
