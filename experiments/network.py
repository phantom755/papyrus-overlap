"""A small 3D segmentation baseline for the label comparison."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


def layer(i, o, stride=1):
    return nn.Sequential(
        nn.Conv3d(i, o, 3, padding=1, stride=stride, bias=False),
        nn.GroupNorm(4, o),
        nn.SiLU(),
    )


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.start = nn.Sequential(layer(1, 8), layer(8, 8))
        self.down1 = nn.Sequential(layer(8, 16, 2), layer(16, 16))
        self.down2 = nn.Sequential(layer(16, 32, 2), layer(32, 32), layer(32, 32))
        self.up1 = nn.Sequential(layer(48, 16), layer(16, 16))
        self.up2 = nn.Sequential(layer(24, 8), nn.Conv3d(8, 1, 1))

    def forward(self, ct):
        x = ct.float()
        sd, mean = torch.std_mean(x, dim=(1, 2, 3), correction=0, keepdim=True)
        a = self.start(((x - mean) / sd.clamp_min(4)).clamp(-4, 4)[:, None])
        b = self.down1(a)
        c = self.down2(b)
        d = self.up1(
            torch.cat((b, F.interpolate(c, scale_factor=2, mode="nearest")), 1)
        )
        return self.up2(
            torch.cat((a, F.interpolate(d, scale_factor=2, mode="nearest")), 1)
        ).float()[:, 0]


def inside(x):
    return x[:, 4:-4, 4:-4, 4:-4]


def loss(logits, y):
    x = inside(logits)
    y = inside(y)
    ok = (y != 2).float()
    fg = (y == 1).float()
    bce = F.binary_cross_entropy_with_logits(x, fg, reduction="none")
    prob = x.sigmoid() * ok
    dice = (2 * (prob * fg).sum() + 1) / (prob.sum() + fg.sum() + 1)
    return (bce * ok).sum() / ok.sum().clamp_min(1.0) + 1.0 - dice
