"""Export a Stage A checkpoint to ONNX and time CPU inference with onnxruntime (threads limited, to approximate
FathomScan's mini PC), checking the outputs against PyTorch.

    python tools/export_onnx.py --ckpt F:/.../runs/a0_x/best.pt --out F:/.../runs/a0_x/stage_a.onnx --threads 4
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from secreg import samples as SM  # noqa: E402
from secreg.model import CoordNet  # noqa: E402


class Wrapped(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        p = self.m(x)
        return p["ccf"], p["log_b"], p["tissue"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--reps", type=int, default=20)
    a = ap.parse_args()
    import onnxruntime as ort
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    m = CoordNet(ck["backbone"], pretrained=False).eval()
    m.load_state_dict(ck["model"])
    w = Wrapped(m).eval()
    x = torch.randn(1, 1, SM.SIZE, SM.SIZE)
    torch.onnx.export(w, x, a.out, input_names=["image"], output_names=["ccf", "log_b", "tissue"],
                      opset_version=17, dynamo=False)
    so = ort.SessionOptions()
    so.intra_op_num_threads = a.threads
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(a.out, so, providers=["CPUExecutionProvider"])
    xn = x.numpy()
    with torch.no_grad():
        ref = w(x)
    got = sess.run(None, {"image": xn})
    max_diff = float(np.abs(got[0] - ref[0].numpy()).max())
    for _ in range(3):
        sess.run(None, {"image": xn})
    t0 = time.perf_counter()
    for _ in range(a.reps):
        sess.run(None, {"image": xn})
    ms = (time.perf_counter() - t0) / a.reps * 1000
    res = {"backbone": ck["backbone"], "onnx_MB": Path(a.out).stat().st_size / 1e6, "threads": a.threads,
           "ms_per_section": ms, "max_abs_diff_um_vs_torch": max_diff}
    Path(a.out).with_suffix(".bench.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res))


if __name__ == "__main__":
    main()
