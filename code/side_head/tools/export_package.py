"""Export the Stage A and series checkpoints into the CPU package (package/secreg_infer/models) and check that
onnxruntime reproduces PyTorch.

    python tools/export_package.py --stage-a F:/.../runs/v1/best.pt --series F:/.../runs/s1_v1/best.pt
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from secreg import samples as SM  # noqa: E402
from secreg.model import CCF_SCALE, CoordNet  # noqa: E402
from secreg.series_features import N_FEAT  # noqa: E402
from secreg.series_model import SeriesNet  # noqa: E402

PKG = Path(__file__).resolve().parents[1] / "package" / "secreg_infer" / "models"


class StageAOut(torch.nn.Module):
    """The coordinate network's outputs, plus (with a tools/train_tissue_head.py head) a canvas-resolution tissue logit
    from the same decoder features: one network, one pass."""

    def __init__(self, m, head=None):
        super().__init__()
        self.m = m
        self.tissue_head = head

    def forward(self, x):
        m = self.m
        feats = m.enc(x)
        feats = [feats[i] for i in m.idx]
        top = m.lat[-1](feats[-1]) + m.ctx(feats[-1].mean((2, 3)))[..., None, None]
        y = m.smooth[-1](top)
        for i in range(len(feats) - 2, -1, -1):
            y = torch.nn.functional.interpolate(y, size=feats[i].shape[-2:], mode="bilinear", align_corners=False)
            y = m.smooth[i](y + m.lat[i](feats[i]))
        out = m.head(y)
        ccf = m.offset + CCF_SCALE * out[:, :3]
        side = None
        if getattr(m, "ml_abs", False):              # distance from the midline + side: ccf rebuilt from both
            d = (CCF_SCALE * out[:, 2]).abs()
            side = m.side(y)[:, 0]
            ml = m.offset[:, 2] + torch.where(side >= 0, d, -d)
            ccf = torch.cat([ccf[:, :2], ml[:, None]], 1)
        elif getattr(m, "side_aux", False):          # side logit only; coordinates unchanged
            side = m.side(y)[:, 0]
        res = [ccf, out[:, 3] + 4.0, out[:, 4]]
        if m.n_regions:
            res.append(out[:, 5:])
        if self.tissue_head is not None:
            res.append(self.tissue_head(y, x)[:, 0])
        if side is not None:
            res.append(side)
        return tuple(res)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage-a", required=True, nargs="+", help="checkpoint(s); several = an ensemble")
    ap.add_argument("--series", default=None)
    ap.add_argument("--out", default=str(PKG))
    ap.add_argument("--atlas", default=None, help="atlas folder: also write the brain / olfactory masks")
    ap.add_argument("--tissue-seg", default=None, help="tools/train_tissue_seg.py checkpoint -> tissue_seg.onnx")
    ap.add_argument("--fp32", action="store_true", help="keep stage_a.onnx in float (default: its matrix products in "
                                                         "8-bit integers, ~1.5x faster on CPU, coordinates within ~6 um)")
    ap.add_argument("--tissue-head", default=None, help="tools/train_tissue_head.py checkpoint: stage_a.onnx gets a "
                                                         "'tissue_fine' output (canvas resolution) and needs no tissue_seg.onnx")
    a = ap.parse_args()
    import onnxruntime as ort
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    info = {}
    for i, ckp in enumerate(a.stage_a):                    # first = stage_a.onnx; more = ensemble members
        name = "stage_a.onnx" if i == 0 else f"stage_a_{i + 1}.onnx"
        ck = torch.load(ckp, map_location="cpu", weights_only=False)
        m = CoordNet(ck["backbone"], pretrained=False).eval()
        m.load_state_dict(ck["model"])                 # adds the side head for an ml_abs checkpoint
        head = None
        if a.tissue_head and i == 0:
            from tools.train_tissue_head import TissueHead
            hck = torch.load(a.tissue_head, map_location="cpu", weights_only=False)
            head = TissueHead(ch=hck.get("ch", 32), down=hck.get("down", 1)).eval()
            head.load_state_dict(hck["head"])
        w = StageAOut(m, head).eval()
        x = torch.randn(1, 1, SM.SIZE, SM.SIZE)
        names = ["ccf", "log_b", "tissue"] + (["region"] if m.n_regions else []) + (["tissue_fine"] if head is not None else []) + (["side"] if m.ml_abs else []) + (["side_aux"] if getattr(m, "side_aux", False) else [])
        torch.onnx.export(w, x, out / name, input_names=["image"], output_names=names, opset_version=17, dynamo=False)
        with torch.no_grad():
            refs = w(x)
            ref0 = m(x)["ccf"].numpy()
        gots = ort.InferenceSession(str(out / name), providers=["CPUExecutionProvider"]).run(None, {"image": x.numpy()})
        assert np.abs(refs[0].numpy() - ref0).max() < 1e-2, "export wrapper differs from CoordNet.forward"
        got, ref = gots[0], refs[0].numpy()
        if head is not None:
            info["tissue_head"] = {"ckpt": str(a.tissue_head), "max_diff_logit": float(np.abs(gots[-1] - refs[-1].numpy()).max())}
        info[name] = {"ckpt": str(ckp), "backbone": ck["backbone"], "max_diff_um": float(np.abs(got - ref).max()),
                      "n_regions": int(m.n_regions),
                      "MB": (out / name).stat().st_size / 1e6}
        if not a.fp32:
            from onnxruntime.quantization import QuantType, quantize_dynamic
            from onnxruntime.quantization.shape_inference import quant_pre_process
            pre = out / (name + ".pre")
            quant_pre_process(str(out / name), str(pre))
            quantize_dynamic(str(pre), str(out / name), weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul", "Gemm"])
            pre.unlink()
            q = ort.InferenceSession(str(out / name), providers=["CPUExecutionProvider"]).run(None, {"image": x.numpy()})[0]
            info[name].update({"int8_matmul": True, "int8_median_diff_um": float(np.median(np.linalg.norm(q - got, axis=1))),
                               "MB": (out / name).stat().st_size / 1e6})
    if a.tissue_seg:
        from tools.train_tissue_seg import TissueSeg
        tck = torch.load(a.tissue_seg, map_location="cpu", weights_only=False)
        tm = TissueSeg().eval()
        tm.load_state_dict(tck["model"])
        x = torch.rand(1, 1, 320, 448)
        torch.onnx.export(tm, x, out / "tissue_seg.onnx", input_names=["image"], output_names=["logit"], opset_version=17,
                          dynamo=False, dynamic_axes={"image": {2: "h", 3: "w"}, "logit": {2: "h", 3: "w"}})
        sess = ort.InferenceSession(str(out / "tissue_seg.onnx"), providers=["CPUExecutionProvider"])
        x2 = torch.rand(1, 1, 256, 384)
        with torch.no_grad():
            ref = tm(x2).numpy()
        got = sess.run(None, {"image": x2.numpy()})[0]
        info["tissue_seg.onnx"] = {"ckpt": str(a.tissue_seg), "um_per_px": float(tck.get("um_per_px", 6.0)),
                                   "max_diff": float(np.abs(got - ref).max()),
                                   "MB": (out / "tissue_seg.onnx").stat().st_size / 1e6}
    if a.series:
        sck = torch.load(a.series, map_location="cpu", weights_only=False)
        rule_base = bool(sck.get("rule_base", False))
        net = SeriesNet(rule_base=rule_base).eval()
        net.load_state_dict(sck["model"])
        nf = N_FEAT + (3 if rule_base else 0)
        L = 23
        F = torch.randn(1, L, nf) * 0.3
        N = torch.arange(L, dtype=torch.float32)[None] * 2
        M = torch.ones(1, L, dtype=torch.bool)
        torch.onnx.export(net, (F, N, M), out / "series.onnx", input_names=["feats", "numbers", "mask"],
                          output_names=["planes"], opset_version=17, dynamo=False,
                          dynamic_axes={"feats": {1: "L"}, "numbers": {1: "L"}, "mask": {1: "L"}, "planes": {1: "L"}})
        sess = ort.InferenceSession(str(out / "series.onnx"), providers=["CPUExecutionProvider"])
        diffs = []
        for L2 in (5, 23, 61):
            F2 = torch.randn(1, L2, nf) * 0.3
            N2 = torch.arange(L2, dtype=torch.float32)[None] * 3
            M2 = torch.ones(1, L2, dtype=torch.bool)
            with torch.no_grad():
                r = net(F2, N2, M2).numpy()
            g = sess.run(None, {"feats": F2.numpy(), "numbers": N2.numpy(), "mask": M2.numpy()})[0]
            diffs.append(float(np.abs(g - r).max()))
        info["series"] = {"ckpt": str(a.series), "rule_base": rule_base, "max_diff": max(diffs), "MB": (out / "series.onnx").stat().st_size / 1e6}
    if a.atlas:
        from secreg import synth as S
        at = S.Atlas(a.atlas, device="cpu")
        lab = np.load(Path(a.atlas) / "labels_25.npy")
        ids = np.load(Path(a.atlas) / "label_ids_25.npy")
        olf = set().union(*(at.desc.get(x, set()) for x in ("MOB", "AOB", "onl", "AON", "TT", "DP", "lotg", "aco")))
        brain = lab > 0
        bulb = np.isin(ids, list(olf))[lab] & brain
        np.savez_compressed(out / "masks_25.npz", shape=np.array(lab.shape), brain=np.packbits(brain.ravel()),
                            olfactory=np.packbits(bulb.ravel()))
        from secreg.regions import REGIONS, region_volume
        np.savez_compressed(out / "regions_25.npz", regions=region_volume(a.atlas), names=np.array(REGIONS))
        info["regions"] = {"MB": (out / "regions_25.npz").stat().st_size / 1e6, "n": len(REGIONS)}
        info["masks"] = {"MB": (out / "masks_25.npz").stat().st_size / 1e6,
                         "source": "Allen CCFv3 2017 annotation, 25 um (olfactory = MOB AOB onl AON TT DP lotg aco)"}
    (out / "models.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
