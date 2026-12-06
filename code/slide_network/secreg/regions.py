"""Coarse atlas regions for an auxiliary region-label head and region-based placement: the borders experts align by eye
(cortical layers, hippocampal fields, striatal parts, the major divisions, fibre tracts, ventricles). Classes are
derived from the CCFv3 structure graph; 0 = outside the brain.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

REGIONS = ["outside", "L1", "L2/3", "L4", "L5", "L6a", "L6b", "Isocortex other",
           "MOB", "AOB", "AON", "OLF other",
           "CA1", "CA2", "CA3", "DG", "HPF other",
           "CTXsp", "CP", "ACB", "OT", "LS", "STR other", "PAL",
           "TH", "HY", "MB", "P", "MY", "CBX", "CBN", "fiber tracts", "VS", "other"]
N_REGIONS = len(REGIONS)


def _graph(atlas_dir):
    g = json.loads((Path(atlas_dir) / "structure_graph_1.json").read_text())["msg"][0]
    acr, desc = {}, {}

    def walk(n):
        acr[n["id"]] = n["acronym"]
        ids = {n["id"]}
        for c in n.get("children", []):
            ids |= walk(c)
        desc[n["acronym"]] = ids
        return ids
    walk(g)
    return acr, desc


def class_of_ids(atlas_dir) -> dict:
    """Structure id -> region class."""
    acr, desc = _graph(atlas_dir)
    out = {}
    R = {r: i for i, r in enumerate(REGIONS)}
    order = [("fiber tracts", "fiber tracts"), ("VS", "VS"), ("CBX", "CBX"), ("CBN", "CBN"), ("MY", "MY"),
             ("P", "P"), ("MB", "MB"), ("HY", "HY"), ("TH", "TH"), ("PAL", "PAL"), ("STR", "STR other"),
             ("CP", "CP"), ("ACB", "ACB"), ("OT", "OT"), ("LS", "LS"), ("CTXsp", "CTXsp"), ("HPF", "HPF other"),
             ("CA1", "CA1"), ("CA2", "CA2"), ("CA3", "CA3"), ("DG", "DG"), ("OLF", "OLF other"), ("AON", "AON"),
             ("MOB", "MOB"), ("AOB", "AOB")]
    for i in acr:
        out[i] = R["other"]
    for a, r in order:                       # later (more specific) entries win
        for i in desc.get(a, set()):
            out[i] = R[r]
    for i in desc.get("Isocortex", set()):
        a = acr[i]
        if a.endswith("2/3") or a.endswith("2") or a.endswith("3"):
            out[i] = R["L2/3"]
        elif a.endswith("6a"):
            out[i] = R["L6a"]
        elif a.endswith("6b"):
            out[i] = R["L6b"]
        elif a.endswith("1"):
            out[i] = R["L1"]
        elif a.endswith("4") or a.endswith("4/5"):
            out[i] = R["L4"]
        elif a.endswith("5"):
            out[i] = R["L5"]
        else:
            out[i] = R["Isocortex other"]
    return out


def compact_lut(atlas_dir, res: int = 25) -> np.ndarray:
    """Compact label index (labels_{res}.npy values, index into label_ids) -> region class; index 0 = outside."""
    ids = np.load(Path(atlas_dir) / f"label_ids_{res}.npy")
    c = class_of_ids(atlas_dir)
    lut = np.array([c.get(int(i), REGIONS.index("other")) for i in ids], np.uint8)
    lut[ids == 0] = 0
    return lut


def region_volume(atlas_dir, res: int = 25) -> np.ndarray:
    """(AP, DV, ML) uint8 region-class volume at `res` um."""
    lab = np.load(Path(atlas_dir) / f"labels_{res}.npy")
    lut = compact_lut(atlas_dir, res)
    return lut[lab]
