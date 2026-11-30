"""A tiny detector-shaped network for the toolchain smoke tests (tools/train/smoke_*.py).

It uses every operator kind SCRFD-0.5GF, YOLOv5n-0.5-face and ESPDet-Pico rely on: strided and
depthwise convolutions with BN and ReLU, a nearest-neighbour upsample with a lateral add (FPN), a
concat, and a sigmoid score head beside a raw box head. Input 1x3x128x160 (a multiple of 32).
Plain torch, so it runs under both images (torch 2.10 and 2.2).
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

INPUT_SHAPE = (1, 3, 128, 160)


def conv_bn_relu(cin: int, cout: int, k: int = 3, stride: int = 1, groups: int = 1) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(cin, cout, k, stride, k // 2, groups=groups, bias=False),
                         nn.BatchNorm2d(cout), nn.ReLU())


class TinyDetector(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stem = conv_bn_relu(3, 8, 3, 2)                 # 64x80
        self.dw = conv_bn_relu(8, 8, 3, 1, groups=8)         # depthwise
        self.pw = conv_bn_relu(8, 16, 1)                     # pointwise
        self.down = conv_bn_relu(16, 32, 3, 2)               # 32x40
        self.lateral = nn.Conv2d(32, 16, 1)
        self.fuse = conv_bn_relu(32, 32, 3)
        self.cls = nn.Conv2d(32, 2, 1)                       # 2 anchors' face scores
        self.box = nn.Conv2d(32, 8, 1)                       # 2 anchors x 4 box offsets

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        p = self.pw(self.dw(self.stem(x)))
        d = self.down(p)
        up = F.interpolate(self.lateral(d), scale_factor=2.0, mode="nearest")
        f = self.fuse(torch.cat([p + up, p], dim=1))
        return torch.sigmoid(self.cls(f)), self.box(f)


def make(seed: int = 2026) -> TinyDetector:
    torch.manual_seed(seed)
    model = TinyDetector()
    # Give BN non-trivial statistics, as a trained network would have
    model.train()
    with torch.no_grad():
        for _ in range(8):
            model(images(8, seed + 1))
    return model.eval()


def images(n: int, seed: int) -> torch.Tensor:
    """Image-like inputs in [0, 1]: smooth gradients plus noise, not plain uniform noise."""
    g = torch.Generator().manual_seed(seed)
    b, c, h, w = n, *INPUT_SHAPE[1:]
    yy = torch.linspace(0, 1, h).view(1, 1, h, 1)
    xx = torch.linspace(0, 1, w).view(1, 1, 1, w)
    base = torch.rand(b, c, 1, 1, generator=g) * yy + torch.rand(b, c, 1, 1, generator=g) * xx
    return (0.5 * base + 0.5 * torch.rand(b, c, h, w, generator=g)).clamp(0, 1)
