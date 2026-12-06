"""the author's grouping truth (FathomScan-handoff/grouping_truth, 12 lab slides) as slide-model targets: each slide's
DAPI overview (slides_for_model, 10.1 um/px, turned as the truth) at the model's 25 um/px, normalised, with a
section id per tissue pixel and an ignore mask.

The truth gives each section as its pieces' boxes (cutting order; drawn boxes included). Tissue: the slide's
glass/tissue level (Otsu on the log of the smoothed overview), lowered inside a box to the box's own level where a
section is faint. Each connected piece of tissue goes to the box holding most of it, and so to that box's section;
where a component spans two boxes (touching pieces) each pixel goes to the box it lies in, and pixels inside both
are ignored. Bright matter in no box (slide edge, debris) is glass: the author reviewed each slide and drew a box round
every piece the finder missed. A box's own (lower) level is used only if it leaves glass in the box.

    python tools/real_slide_targets.py --slides .../slides_for_model --truth .../grouping_truth --out .../real_slides
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import tifffile
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from secreg import slides as SL  # noqa: E402

CHANNEL = "385"
# Sections whose grouping the author is not sure of (2026-10-31; truth section indices, cutting order): the smallest
# frontal sections (bulb tips). Ignored - neither trained on nor scored.
UNSURE = {"13oct_slot1": [0, 1], "19oct_1624_slot1": list(range(11))}


def otsu(v: np.ndarray) -> float:
    hist, edges = np.histogram(v, 256)
    p = hist / max(hist.sum(), 1)
    w = np.cumsum(p)
    mu = np.cumsum(p * (edges[:-1] + edges[1:]) / 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        b = (mu[-1] * w - mu) ** 2 / (w * (1 - w))
    return float((edges[:-1] + edges[1:])[np.nanargmax(b)] / 2)


def targets(img: np.ndarray, sections: list, upx: float) -> tuple:
    """img (H, W) raw overview; sections: lists of boxes in overview px. -> (section map int16, ignore bool)."""
    sm = ndi.gaussian_filter(img.astype(np.float32), max(1.0, 20.0 / upx))
    pos = sm[sm > 0]
    level = float(np.expm1(otsu(np.log1p(pos))))
    tissue = sm > level
    H, W = img.shape
    boxes = []                                                     # (section, r0, c0, r1, c1)
    for k, sec in enumerate(sections):
        for r0, c0, r1, c1 in sec:
            r0, c0 = max(0, int(np.floor(r0))), max(0, int(np.floor(c0)))
            r1, c1 = min(H, int(np.ceil(r1))), min(W, int(np.ceil(c1)))
            if r1 <= r0 or c1 <= c0:
                continue
            boxes.append((k, r0, c0, r1, c1))
            sub = sm[r0:r1, c0:c1]
            lb = float(np.expm1(otsu(np.log1p(sub[sub > 0])))) if (sub > 0).sum() > 50 else level
            if lb < level and (sub > lb).mean() < 0.75:            # a faint section: its own level, in its box,
                tissue[r0:r1, c0:c1] |= sub > lb                   # unless that level takes the glass too
    tissue = ndi.binary_opening(tissue, iterations=1)
    owner = np.full((H, W), -1, np.int32)        # section per pixel by its boxes; -2 = boxes of two different
    for k, r0, c0, r1, c1 in boxes:              # sections (boxes of one section's own pieces may overlap freely)
        v = owner[r0:r1, c0:c1]
        v[:] = np.where((v == -1) | (v == k), k, -2)
    lab, n = ndi.label(tissue)
    sec_map = np.full((H, W), -1, np.int16)
    ignore = np.zeros((H, W), bool)
    objs = ndi.find_objects(lab)
    for i, sl in enumerate(objs, 1):
        comp = lab[sl] == i
        own = owner[sl][comp]
        inside = own[own >= 0]
        if inside.size == 0 and not (own == -2).any():             # in no box: the author drew every piece the
            continue                                               # finder missed, so this is not tissue
        tgt_sec = sec_map[sl]
        if inside.size:
            counts = np.bincount(inside)
            top = int(counts.argmax())
            if counts[top] >= 0.85 * comp.sum():                   # one section holds it: all of it is that one
                tgt_sec[comp] = top
                continue
        o = owner[sl]                                              # touching sections: each pixel by its boxes
        m_in = comp & (o >= 0)
        tgt_sec[m_in] = o[m_in]
        ignore[sl][comp & (o == -2)] = True                        # two sections' boxes: unknown; none: glass
    for k in {b[0] for b in boxes}:              # haze / debris in a box: a blob of the section that is under 15 % of
        glab, ng = ndi.label(sec_map == k)       # the largest of the section's blobs in every box it lies in
        if ng < 2:
            continue
        keep = np.zeros(ng + 1, bool)
        for kk, r0, c0, r1, c1 in boxes:
            if kk != k:
                continue
            sz = np.bincount(glab[r0:r1, c0:c1].ravel(), minlength=ng + 1)
            sz[0] = 0
            if sz.max() > 0:
                keep |= sz >= 0.15 * sz.max()
        sec_map[(glab > 0) & ~keep[glab]] = -1
    return sec_map, ignore


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--slides", required=True)
    ap.add_argument("--truth", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((Path(a.slides) / "slides.json").read_text())["truth"]
    info = {}
    for name, m in meta.items():
        img = tifffile.imread(Path(a.slides) / m["files"][CHANNEL]).astype(np.float32)
        t = json.loads((Path(a.truth) / f"{name}_truth.json").read_text())
        f = float(m["to_truth_box_units"])
        secs = [[[v / f for v in b] for b in s] for s in t["sections"]]
        sec, ign = targets(img, secs, m["um_per_px"])
        unsure = np.isin(sec, UNSURE.get(name, []))
        ign |= ndi.binary_dilation(unsure, iterations=3)
        sec[unsure] = -1
        z = m["um_per_px"] / SL.PX_UM                               # to the model's 25 um/px
        img25 = ndi.zoom(img, z, order=1)
        sec25 = ndi.zoom(sec, z, order=0)
        ign25 = ndi.zoom(ign.astype(np.uint8), z, order=0).astype(bool)
        np.savez_compressed(out / f"{name}.npz", image=SL.normalise(img25).astype(np.float16), section=sec25,
                            ignore=ign25)
        found = np.unique(sec25[sec25 >= 0])
        info[name] = {"part": m["part"], "sections": len(t["sections"]) - len(UNSURE.get(name, [])),
                      "unsure": len(UNSURE.get(name, [])), "sections_with_tissue": int(len(found)),
                      "ignored_frac": round(float(ign25.mean()), 4), "shape": list(sec25.shape)}
        print(name, info[name], flush=True)
    (out / "real_slides.json").write_text(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
