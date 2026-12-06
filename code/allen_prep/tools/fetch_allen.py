"""Download Allen coronal section images with their CCFv3 anchorings.

    python tools/fetch_allen.py --out <root>/data/allen --ish 60 --conn 20

Writes <out>/datasets.json (every candidate data set, with its split), <out>/images/<id>.jpg and
<out>/sections.jsonl (one line per image: ids, split, size, anchoring). Splits are by specimen
(train / val / test = 80 / 10 / 10 by a hash of the specimen id), so no brain is in two splits; data sets are
drawn with a fixed seed. Re-running skips what is already there.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from secreg import allen  # noqa: E402
from secreg.heldout import HELDOUT_SPECIMENS  # noqa: E402

DOWNSAMPLE = {"ish": 3, "conn": 5}        # ISH ~1.05 um/px -> ~8.4; connectivity ~0.35 um/px -> ~11.2


def split_of(specimen_id: int) -> str:
    h = int(hashlib.sha1(f"specimen{specimen_id}".encode()).hexdigest(), 16) % 100
    return "train" if h < 80 else ("val" if h < 90 else "test")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--ish", type=int, default=60, help="number of ISH data sets")
    ap.add_argument("--conn", type=int, default=20, help="number of connectivity data sets")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    out = Path(a.out)
    (out / "images").mkdir(parents=True, exist_ok=True)

    cand_file = out / "datasets.json"
    if cand_file.exists():
        cands = json.loads(cand_file.read_text())
    else:
        cands = []
        for product in ("ish", "conn"):
            ds = allen.coronal_datasets(product)
            print(f"{product}: {len(ds)} coronal data sets with a 3-D alignment", flush=True)
            cands += ds
        for d in cands:
            d["split"] = split_of(d["specimen_id"])
        cand_file.write_text(json.dumps(cands))
    for d in cands:                                  # external test brains: never downloaded for training
        if d["specimen_id"] in HELDOUT_SPECIMENS:
            d["split"] = "heldout"

    rng = np.random.default_rng(a.seed)
    chosen = []
    for product, n in (("ish", a.ish), ("conn", a.conn)):
        pool = [d for d in cands if d["product"] == product]
        order = rng.permutation(len(pool))      # same order for any n, so larger n extends smaller n
        chosen += [pool[i] for i in order[:n] if pool[i]["split"] != "heldout"]

    done = set()
    sec_file = out / "sections.jsonl"
    if sec_file.exists():
        for line in sec_file.read_text().splitlines():
            done.add(json.loads(line)["section_image_id"])
    lock = threading.Lock()

    def one(ds, im):
        p = out / "images" / f"{im['section_image_id']}.jpg"
        data = allen.download_image(im["section_image_id"], DOWNSAMPLE[ds["product"]])
        w, h = Image.open(io.BytesIO(data)).size
        p.write_bytes(data)
        anch = allen.anchoring_for(ds, im, w, h)
        rec = {k: ds[k] for k in ("data_set_id", "specimen_id", "product", "split", "section_thickness")}
        rec.update({k: im[k] for k in ("section_image_id", "section_number", "width_full", "height_full",
                                       "resolution_um", "tsv")})
        rec.update({"tvr": ds["tvr"], "width": w, "height": h, "downsample": DOWNSAMPLE[ds["product"]],
                    "anchoring": [round(float(x), 5) for x in anch]})
        with lock, sec_file.open("a") as f:
            f.write(json.dumps(rec) + "\n")

    jobs = []
    for i, ds in enumerate(chosen):
        ims = [im for im in allen.section_images(ds["data_set_id"]) if im["section_image_id"] not in done]
        jobs += [(ds, im) for im in ims]
        print(f"[{i + 1}/{len(chosen)}] data set {ds['data_set_id']} ({ds['product']}, {ds['split']}): "
              f"{len(ims)} new images", flush=True)
    print(f"downloading {len(jobs)} images", flush=True)
    n_ok = n_bad = 0
    with ThreadPoolExecutor(a.threads) as pool:
        futs = [pool.submit(one, ds, im) for ds, im in jobs]
        for k, f in enumerate(as_completed(futs)):
            try:
                f.result()
                n_ok += 1
            except Exception as e:                              # noqa: BLE001
                n_bad += 1
                print("failed:", repr(e)[:200], flush=True)
            if (k + 1) % 200 == 0:
                print(f"  {k + 1}/{len(jobs)}", flush=True)
    print(f"done: {n_ok} downloaded, {n_bad} failed", flush=True)


if __name__ == "__main__":
    main()
