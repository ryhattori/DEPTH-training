"""Stage A network: a section image (1 channel, 25 um/px) -> a dense map of CCF coordinates at stride 4, with a
per-cell scale b (Laplace) of their error and a tissue logit. The plane (anchoring) is fitted to the map
afterwards (secreg.fit)."""
from __future__ import annotations

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

CCF_OFFSET = (6600.0, 4000.0, 5700.0)     # roughly the brain's centre (AP, DV, ML um)
CCF_SCALE = 5000.0


class ConvBlock(nn.Sequential):
    def __init__(self, cin, cout):
        super().__init__(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.GroupNorm(16, cout), nn.GELU())


class CoordNet(nn.Module):
    def __init__(self, backbone: str = "convnext_tiny", pretrained: bool = True, dec: int = 128, in_chans: int = 1,
                 weights: str | None = None, n_regions: int = 0, n_group: int = 0, ml_abs: bool = False,
                 side_aux: bool = False):
        """`weights`: a timm-format state dict file to start the encoder from instead of timm's own pretrained
        weights (e.g. DINOv3 ConvNeXt via tools/convert_dinov3.py); the RGB stem is summed to `in_chans` by timm."""
        super().__init__()
        kw = {}
        if weights:
            pretrained = True
            kw["pretrained_cfg_overlay"] = dict(file=weights, num_classes=0)
        enc = timm.create_model(backbone, pretrained=pretrained, features_only=True, in_chans=in_chans, **kw)
        red = enc.feature_info.reduction()
        idx = [i for i, r in enumerate(red) if r in (4, 8, 16, 32)]
        idx = [max(i for i in idx if red[i] == r) for r in (4, 8, 16, 32)]   # last stage at each stride
        self.enc = enc
        self.idx = idx
        chs = [enc.feature_info.channels()[i] for i in idx]
        self.lat = nn.ModuleList([nn.Conv2d(c, dec, 1) for c in chs])
        self.ctx = nn.Linear(chs[-1], dec)                                 # global context, broadcast
        self.smooth = nn.ModuleList([ConvBlock(dec, dec) for _ in chs])
        # 5 = CCF xyz, log error scale, tissue; + n_regions logits of the coarse atlas region (secreg/regions.py)
        self.n_regions = n_regions
        self.head = nn.Sequential(ConvBlock(dec, dec), ConvBlock(dec, dec), nn.Conv2d(dec, 5 + n_regions, 1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        self.register_buffer("offset", torch.tensor(CCF_OFFSET).view(1, 3, 1, 1))
        # region model (several sections on one canvas): a per-cell section-identity embedding (n_group dims; cells of
        # one section close, of different sections apart) + a logit: this cell's piece lies flipped relative to the
        # larger part of its section
        self.n_group = n_group
        # ml_abs: the ML output is the distance from the midline (unambiguous for a lone hemisphere or half, which looks
        # like either side), and a separate logit says which side (> 0: ML above the midline); "ccf" is rebuilt from both
        self.ml_abs = ml_abs
        # side_aux: the same side logit as an extra output only - the coordinates stay the signed regression
        self.side_aux = side_aux
        if ml_abs or side_aux:
            self.side = nn.Sequential(ConvBlock(dec, dec), nn.Conv2d(dec, 1, 1))
            nn.init.zeros_(self.side[-1].weight)
            nn.init.zeros_(self.side[-1].bias)
        if ml_abs:
            self.register_buffer("ml_abs_flag", torch.ones(1))
        if n_group:
            self.group = nn.Sequential(ConvBlock(dec, dec), ConvBlock(dec, dec), nn.Conv2d(dec, n_group + 1, 1))

    def forward(self, x):
        feats = self.enc(x)
        feats = [feats[i] for i in self.idx]
        top = self.lat[-1](feats[-1]) + self.ctx(feats[-1].mean((2, 3)))[..., None, None]
        y = self.smooth[-1](top)
        for i in range(len(feats) - 2, -1, -1):
            y = F.interpolate(y, size=feats[i].shape[-2:], mode="bilinear", align_corners=False)
            y = self.smooth[i](y + self.lat[i](feats[i]))
        out = self.head(y)
        res = {"ccf": self.offset + CCF_SCALE * out[:, :3].float(),         # um
               "log_b": out[:, 3].float() + 4.0,                            # log of the error scale (um): e^4 = 55
               "tissue": out[:, 4].float()}
        if self.ml_abs:
            d = (CCF_SCALE * out[:, 2].float()).abs()                        # um from the midline
            side = self.side(y)[:, 0].float()
            res["ml_abs"], res["side"] = d, side
            ml = self.offset[:, 2] + torch.where(side >= 0, d, -d)
            res["ccf"] = torch.cat([res["ccf"][:, :2], ml[:, None]], 1)
        elif self.side_aux:
            res["side"] = self.side(y)[:, 0].float()
        if self.n_regions:
            res["region"] = out[:, 5:].float()                              # logits (B, K, h, w)
        if self.n_group:
            g = self.group(y)
            res["embed"] = g[:, :self.n_group].float()
            res["flip"] = g[:, self.n_group].float()
        return res

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        """A checkpoint with (or without) a region head loads into either: the head's last layer is rebuilt to the
        checkpoint's size first, so every tool that builds CoordNet(backbone) can load any checkpoint."""
        w = state_dict.get("head.2.weight")
        if w is not None and w.shape[0] != self.head[-1].out_channels:
            old = self.head[-1]
            self.head[-1] = nn.Conv2d(old.in_channels, w.shape[0], 1).to(old.weight.device, old.weight.dtype)
            self.n_regions = int(w.shape[0]) - 5
        if not (self.ml_abs or self.side_aux) and any(k.startswith("side.") for k in state_dict):
            # a checkpoint with a side head: side_aux unless it says ml_abs ("ml_abs_flag")
            dec = self.head[-1].in_channels
            dev = self.head[-1].weight.device
            self.side = nn.Sequential(ConvBlock(dec, dec), nn.Conv2d(dec, 1, 1)).to(dev)
            if "ml_abs_flag" in state_dict:
                self.ml_abs = True
                self.register_buffer("ml_abs_flag", torch.ones(1, device=dev))
            else:
                self.side_aux = True
        return super().load_state_dict(state_dict, strict=strict, assign=assign)


def laplace_loss(pred, ccf_t, valid, tissue_t):
    """Laplace NLL of the coordinate error (Euclidean, um) on valid cells + BCE of the tissue fraction. With an ml_abs
    model the ML part of the error is on the distance from the midline (the side is learned separately)."""
    if "ml_abs" in pred:
        mid = CCF_OFFSET[2]
        diff = torch.cat([pred["ccf"][:, :2] - ccf_t[:, :2], (pred["ml_abs"] - (ccf_t[:, 2] - mid).abs())[:, None]], 1)
        err = torch.linalg.vector_norm(diff, dim=1)
    else:
        err = torch.linalg.vector_norm(pred["ccf"] - ccf_t, dim=1)              # (B, H, W) um
    lb = pred["log_b"].clamp(1.0, 9.0)
    nll = err / lb.exp() + lb
    v = valid.float()
    l_coord = (nll * v).sum() / v.sum().clamp(min=1)
    l_tis = F.binary_cross_entropy_with_logits(pred["tissue"], tissue_t)
    with torch.no_grad():
        med = err[valid].median() if valid.any() else err.new_tensor(0.0)
    return l_coord + l_tis, {"coord_nll": l_coord.detach(), "tissue_bce": l_tis.detach(), "median_err_um": med}
