"""Series model: a transformer over the sections of one brain (in section-number order) that refines every
section's plane (ap_c, ml_tilt, dv_tilt) from all of them jointly."""
from __future__ import annotations

import torch
import torch.nn as nn

from .series_features import N_FEAT

N_POS = 4
SCALE = torch.tensor([500.0, 5.0, 5.0])          # output units: ap_c um, tilts deg


def position_features(numbers: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """numbers (B, L) float, mask (B, L) bool -> (B, L, N_POS): relative position in the series, the gaps to the
    previous and next section (in numbers, log), and the series length (log)."""
    big = 1e9
    nmin = torch.where(mask, numbers, torch.full_like(numbers, big)).min(1, keepdim=True).values
    nmax = torch.where(mask, numbers, torch.full_like(numbers, -big)).max(1, keepdim=True).values
    span = (nmax - nmin).clamp(min=1)
    rel = (numbers - nmin) / span - 0.5
    prev = torch.cat([numbers[:, :1], numbers[:, :-1]], 1)
    nxt = torch.cat([numbers[:, 1:], numbers[:, -1:]], 1)
    g1 = torch.log1p((numbers - prev).abs())
    g2 = torch.log1p((nxt - numbers).abs())
    ln = torch.log(mask.float().sum(1, keepdim=True).clamp(min=1)).expand_as(rel)
    return torch.stack([rel, g1, g2, ln / 4], -1)


def rule_planes(planes, numbers, iters: int = 10, delta_ap: float = 150.0, delta_deg: float = 2.0):
    """The rule-based series answer, in plane parameters: one robust tilt pair for the brain and AP on a robust
    straight line in section number. planes (L, 3) = (ap_c, ml_tilt, dv_tilt), numbers (L,) -> (L, 3)."""
    import numpy as np
    planes = np.asarray(planes, float)
    x = np.asarray(numbers, float)
    out = planes.copy()
    if len(x) < 3:
        return out
    for j in (1, 2):                                      # Huber mean of each tilt
        m = np.median(planes[:, j])
        for _ in range(iters):
            w = np.minimum(1.0, delta_deg / np.maximum(np.abs(planes[:, j] - m), 1e-6))
            m = float((w * planes[:, j]).sum() / w.sum())
        out[:, j] = m
    X = np.column_stack([x, np.ones_like(x)])
    w = np.ones_like(x)
    for _ in range(iters):
        sw = np.sqrt(w)
        coef, *_ = np.linalg.lstsq(X * sw[:, None], planes[:, 0] * sw, rcond=None)
        w = np.minimum(1.0, delta_ap / np.maximum(np.abs(X @ coef - planes[:, 0]), 1e-6))
    out[:, 0] = X @ coef
    return out


RULE_SCALE = (1000.0, 5.0, 5.0)


class Block(nn.Module):
    """Pre-norm transformer block written out by hand: nn.MultiheadAttention's ONNX export fixes the sequence
    length, this one does not."""

    def __init__(self, d: int, heads: int, dropout: float):
        super().__init__()
        self.h, self.dh = heads, d // heads
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(4 * d, d))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, bias):
        B, L, D = x.shape
        q, k, v = self.qkv(self.n1(x)).reshape(B, L, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        att = (q @ k.transpose(-2, -1)) * (self.dh ** -0.5) + bias            # bias (B, 1, 1, L): -1e4 at padding
        y = (att.softmax(-1) @ v).transpose(1, 2).reshape(B, L, D)
        x = x + self.drop(self.proj(y))
        return x + self.drop(self.mlp(self.n2(x)))


class SeriesNet(nn.Module):
    """rule_base=True: the input also carries the rule-based planes (shared tilt + AP line; 3 more features) and
    the output is that rule answer plus a learned correction (identity at initialisation)."""

    def __init__(self, d: int = 128, layers: int = 4, heads: int = 4, dropout: float = 0.1, rule_base: bool = False):
        super().__init__()
        self.rule_base = rule_base
        self.inp = nn.Sequential(nn.Linear(N_FEAT + N_POS + (3 if rule_base else 0), d), nn.GELU(), nn.Linear(d, d))
        self.blocks = nn.ModuleList([Block(d, heads, dropout) for _ in range(layers)])
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 3))
        nn.init.zeros_(self.out[1].weight)
        nn.init.zeros_(self.out[1].bias)
        self.register_buffer("scale", SCALE.clone())

    def forward(self, feats, numbers, mask):
        """feats (B, L, N_FEAT [+3 rule features]), numbers (B, L), mask (B, L) bool -> refined (ap_c um, ml_tilt,
        dv_tilt) (B, L, 3)."""
        x = torch.cat([feats, position_features(numbers, mask)], -1)
        bias = (~mask).float()[:, None, None, :] * -1e4
        h = self.inp(x)
        for b in self.blocks:
            h = b(h, bias)
        if self.rule_base:
            r = feats[..., N_FEAT:N_FEAT + 3]
            base = torch.stack([(r[..., 0] + 6.6) * 1000, r[..., 1] * 5, r[..., 2] * 5], -1)
        else:
            base = torch.stack([(feats[..., 0] + 6.6) * 1000, feats[..., 1] * 5, feats[..., 2] * 5], -1)
        return base + self.out(h) * self.scale


def with_rule_features(feats_np, numbers_np):
    """Append the rule-based planes (normalised like the plane features) to one series' features (L, N_FEAT)."""
    import numpy as np
    planes = np.stack([(feats_np[:, 0] + 6.6) * 1000, feats_np[:, 1] * 5, feats_np[:, 2] * 5], -1)
    r = rule_planes(planes, numbers_np)
    rf = np.stack([r[:, 0] / 1000 - 6.6, r[:, 1] / 5, r[:, 2] / 5], -1).astype(np.float32)
    return np.concatenate([feats_np, rf], 1)


def plane_point_error(planes, points, mask):
    """planes (B, L, 3) = (ap_c, ml_tilt, dv_tilt); points (B, L, P, 3) true CCF um of tissue; -> (B, L) mean
    out-of-plane distance (um) of the points from the plane."""
    ml, dv = torch.deg2rad(planes[..., 1]), torch.deg2rad(planes[..., 2])
    n = torch.stack([torch.ones_like(ml), torch.tan(dv), torch.tan(ml)], -1)
    n = n / n.norm(dim=-1, keepdim=True)
    p0 = torch.stack([planes[..., 0], torch.full_like(ml, 4000.0), torch.full_like(ml, 5700.0)], -1)
    d = ((points - p0[:, :, None]) * n[:, :, None]).sum(-1).abs()
    return d.mean(-1) * mask
