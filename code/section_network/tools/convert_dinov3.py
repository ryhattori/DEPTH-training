"""Meta's DINOv3 ConvNeXt weights (Hugging Face `DINOv3ConvNextModel` safetensors) -> a timm `convnext_*` state dict,
so CoordNet can start from them (model.CoordNet(..., weights=<file>)). The layers are the same, only names differ.

DINOv3 License (custom, not open source): redistribution of the weights or of models fine-tuned from them must
carry the licence text and show "Built with DINOv3". See the LICENSE.md next to the downloaded weights.

    python tools/convert_dinov3.py E:/.../weights/dinov3-convnext-tiny/model.safetensors \
        E:/.../weights/dinov3_convnext_tiny_timm.pth
"""
from __future__ import annotations

import re
import sys

import torch
from safetensors.torch import load_file


def convert(sd: dict) -> dict:
    out = {}
    for k, v in sd.items():
        if k.startswith("layer_norm."):
            out["head.norm." + k.split(".", 1)[1]] = v
            continue
        m = re.match(r"stages\.(\d+)\.downsample_layers\.(\d+)\.(weight|bias)$", k)
        if m:
            s, j, p = m.groups()
            out[(f"stem.{j}." if s == "0" else f"stages.{s}.downsample.{j}.") + p] = v
            continue
        m = re.match(r"stages\.(\d+)\.layers\.(\d+)\.(.+)$", k)
        if m:
            s, b, rest = m.groups()
            rest = (rest.replace("depthwise_conv", "conv_dw").replace("layer_norm", "norm")
                    .replace("pointwise_conv1", "mlp.fc1").replace("pointwise_conv2", "mlp.fc2"))
            out[f"stages.{s}.blocks.{b}.{rest}"] = v
            continue
        raise KeyError(f"unmapped DINOv3 key {k}")
    return out


def main() -> None:
    src, dst = sys.argv[1], sys.argv[2]
    sd = convert(load_file(src))
    import timm
    arch = {96: "convnext_tiny", 128: "convnext_base", 192: "convnext_large"}
    width = sd["stem.0.weight"].shape[0]
    depth3 = sum(1 for k in sd if re.match(r"stages\.2\.blocks\.\d+\.gamma$", k))
    name = "convnext_small" if (width == 96 and depth3 == 27) else arch[width]
    m = timm.create_model(name, pretrained=False, num_classes=0)
    missing, unexpected = m.load_state_dict(sd, strict=False)
    print(name, "missing:", missing, "unexpected:", unexpected)
    assert not missing and not unexpected
    torch.save(sd, dst)
    print("wrote", dst, len(sd), "tensors")


if __name__ == "__main__":
    main()
