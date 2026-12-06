"""Download the Allen CCFv3 volumes (25 um) used for overlays and synthetic sections, and save them as .npy
in CCF (AP, DV, ML) order.

    python tools/fetch_atlas.py --out <root>/data/atlas

Source: Allen Institute for Brain Science, download.alleninstitute.org/informatics-archive/current-release/
mouse_ccf/ (average_template, ara_nissl, annotation/ccf_2017). Wang et al. 2020, Cell 181:936.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import requests

BASE = "https://download.alleninstitute.org/informatics-archive/current-release/mouse_ccf/"
FILES = {"template": "average_template/average_template_{r}.nrrd",
         "nissl": "ara_nissl/ara_nissl_{r}.nrrd",
         "annotation": "annotation/ccf_2017/annotation_{r}.nrrd"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--res", type=int, default=25)
    a = ap.parse_args()
    import nrrd
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, rel in FILES.items():
        npy = out / f"{name}_{a.res}.npy"
        if npy.exists():
            continue
        src = out / Path(rel.format(r=a.res)).name
        if not src.exists():
            url = BASE + rel.format(r=a.res)
            print("downloading", url, flush=True)
            with requests.get(url, stream=True, timeout=600) as r:
                r.raise_for_status()
                with open(str(src) + ".part", "wb") as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
            Path(str(src) + ".part").rename(src)
        vol, hdr = nrrd.read(str(src))
        print(name, vol.shape, vol.dtype, hdr.get("space directions"), flush=True)
        np.save(npy, vol)
    sg = out / "structure_graph_1.json"                  # Allen structure ontology (adult mouse)
    if not sg.exists():
        r = requests.get("https://api.brain-map.org/api/v2/structure_graph_download/1.json", timeout=300)
        r.raise_for_status()
        sg.write_bytes(r.content)
    # compact label volume: annotation ids (up to ~6e8, not exact in float32) -> 0..K-1, for GPU sampling
    lab = out / f"labels_{a.res}.npy"
    if not lab.exists():
        ann = np.load(out / f"annotation_{a.res}.npy")
        ids, inv = np.unique(ann, return_inverse=True)
        np.save(out / f"label_ids_{a.res}.npy", ids.astype(np.int64))
        np.save(lab, inv.reshape(ann.shape).astype(np.int16))
        print("labels:", len(ids), "distinct ids", flush=True)


if __name__ == "__main__":
    main()
