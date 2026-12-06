"""Read and write QuickNII / DeepSlice alignment files (anchorings per image)."""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

ANCH_COLS = ["ox", "oy", "oz", "ux", "uy", "uz", "vx", "vy", "vz"]


def section_number(filename: str) -> int | None:
    """QuickNII's section number: the digits after '_s' (else None)."""
    m = re.search(r"_s(\d+)", Path(filename).stem)
    return int(m.group(1)) if m else None


def read_csv(path) -> dict:
    """{image file stem: anchoring (9,)} from a DeepSlice/QuickNII CSV with Filenames, ox..vz columns."""
    import pandas as pd
    df = pd.read_csv(path)
    return {Path(str(f)).stem: df.loc[i, ANCH_COLS].to_numpy(float) for i, f in enumerate(df["Filenames"])}


def read_json(path) -> dict:
    """{image file stem: anchoring} from a QuickNII / DeepSlice JSON ('slices': [{filename, anchoring}])."""
    d = json.loads(Path(path).read_text())
    return {Path(s["filename"]).stem: np.asarray(s["anchoring"], float) for s in d["slices"] if s.get("anchoring")}


def write_json(path, entries: list, target: str = "ABA_Mouse_CCFv3_2017_25um.cutlas", aligner: str = "secreg"):
    """entries: [{filename, nr, width, height, anchoring}] -> QuickNII JSON."""
    slices = [{"filename": e["filename"], "nr": int(e["nr"]), "width": int(e["width"]),
               "height": int(e["height"]), "anchoring": [float(x) for x in e["anchoring"]]} for e in entries]
    Path(path).write_text(json.dumps({"name": "", "target": target, "aligner": aligner, "slices": slices},
                                     indent=1))
