"""The slide model (SlideNet weights) as ONNX for DEPTH's slide grouping (depth_registration.slides): fp32, any
height and width that are multiples of 32. Checks the ONNX output against PyTorch on the real slides given, and that
the section maps (slide_model.instances) are identical.

    python tools/export_slide_onnx.py --ckpt runs/slide_v2/final.pt --out slide_seg.onnx --real .../real_slides
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from secreg import slide_model as M  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--real", default=None, help="real_slides folder (real_slide_targets.py) for the parity check")
    a = ap.parse_args()
    model = M.SlideNet()
    model.load_state_dict(torch.load(a.ckpt, map_location="cpu"))
    model.eval()
    x = torch.zeros(1, 1, 256, 384)
    torch.onnx.export(model, x, a.out, input_names=["image"], output_names=["out"], opset_version=17,
                      dynamic_axes={"image": {2: "h", 3: "w"}, "out": {2: "h", 3: "w"}}, dynamo=False)
    print("wrote", a.out, Path(a.out).stat().st_size, "bytes")
    if not a.real:
        return
    import onnxruntime as ort
    sess = ort.InferenceSession(a.out, providers=["CPUExecutionProvider"])
    info = json.loads((Path(a.real) / "real_slides.json").read_text())
    for name in info:
        img = np.load(Path(a.real) / f"{name}.npz")["image"].astype(np.float32)
        h, w = img.shape
        H, W = (h + 31) // 32 * 32, (w + 31) // 32 * 32
        xp = np.pad(img, ((0, H - h), (0, W - w)))[None, None]
        with torch.no_grad():
            pt = model(torch.from_numpy(xp))[0, :, :h, :w].numpy()
        po = sess.run(None, {"image": xp})[0][0, :, :h, :w]
        same = np.array_equal(M.instances(pt), M.instances(po))
        print(name, "max |diff|", float(np.abs(pt - po).max()), "section maps identical", same, flush=True)


if __name__ == "__main__":
    main()
