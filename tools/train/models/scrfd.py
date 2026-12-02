"""SCRFD-0.5GF (InsightFace `scrfd_500m_bnkps`) in plain PyTorch, landmark head dropped (§0.1, S-*).

    from tools.train.models import scrfd
    model = scrfd.pretrained()                      # official weights, BN kept (folded at conversion)
    outputs = model(x)                              # x: N x 3 x H x W RGB, normalised by normalise()
    boxes, scores = scrfd.decode(outputs, (H, W))   # per image, model-input pixels

The modules mirror InsightFace's mmdet code (MobileNetV1 backbone, PAFPN neck, SCRFDHead with
depthwise stacked convs and BN, cls/reg shared, 2 anchors per cell) so the checkpoint loads by name;
tests/test_scrfd.py checks the outputs against InsightFace's own ONNX export of the same weights.

Outputs, in this order: scores at strides 8, 16, 32 (N x 2 x H/s x W/s, after the sigmoid, as in
InsightFace's export), then box distances at strides 8, 16, 32 (N x 8 x H/s x W/s: per anchor
left, top, right, bottom from the cell's corner, in units of the stride). Input sides must be
multiples of 32.
"""
from __future__ import annotations

import re
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

WEIGHTS_URL = "https://huggingface.co/public-data/insightface/resolve/main/models/scrfd_500m_bnkps/model.pth"
WEIGHTS_SHA256 = "b04315df8db019067edacaceb73484e531981442f321432b8bf003e9812d6b3d"
# Published WIDER FACE val AP (Easy / Medium / Hard) of SCRFD_500M_KPS at 640, the port check's target
PUBLISHED_AP = (90.97, 88.44, 69.49)

STRIDES = (8, 16, 32)
ANCHORS_PER_CELL = 2
# Square anchors per stride (base size x scales 1, 2), used by the ATSS assigner in training
ANCHOR_SIZES = {8: (16, 32), 16: (64, 128), 32: (256, 512)}
MEAN, STD = 127.5, 128.0

STAGE_PLANES = (16, 16, 40, 72, 152, 288)
STAGE_BLOCKS = (2, 3, 2, 6)
NECK_CHANNELS = 16
HEAD_CHANNELS = 64


def normalise(x: torch.Tensor) -> torch.Tensor:
    """RGB in [0, 255] -> SCRFD's input."""
    return (x - MEAN) / STD


def conv_bn(cin: int, cout: int, stride: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(cin, cout, 3, stride, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU())


def conv_dw(cin: int, cout: int, stride: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(cin, cin, 3, stride, 1, groups=cin, bias=False), nn.BatchNorm2d(cin), nn.ReLU(),
                         nn.Conv2d(cin, cout, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU())


class Backbone(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        p = STAGE_PLANES
        self.stem = nn.Sequential(conv_bn(3, p[0], 2), conv_dw(p[0], p[1], 1))
        for i, blocks in enumerate(STAGE_BLOCKS):
            layers = [conv_dw(p[i + 1], p[i + 2], 2)] + [conv_dw(p[i + 2], p[i + 2], 1) for _ in range(blocks - 1)]
            self.add_module(f"layer{i + 1}", nn.Sequential(*layers))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        x = self.layer1(self.stem(x))
        c3 = self.layer2(x)
        c4 = self.layer3(c3)
        return c3, c4, self.layer4(c4)


class Conv(nn.Module):
    """mmcv ConvModule without norm or activation (the neck's convs)."""

    def __init__(self, cin: int, cout: int, k: int, stride: int = 1) -> None:
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, k, stride, k // 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class PAFPN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        c = NECK_CHANNELS
        self.lateral_convs = nn.ModuleList(Conv(cin, c, 1) for cin in STAGE_PLANES[3:])
        self.fpn_convs = nn.ModuleList(Conv(c, c, 3) for _ in range(3))
        self.downsample_convs = nn.ModuleList(Conv(c, c, 3, 2) for _ in range(2))
        self.pafpn_convs = nn.ModuleList(Conv(c, c, 3) for _ in range(2))

    def forward(self, feats: tuple[torch.Tensor, ...]) -> list[torch.Tensor]:
        lat = [conv(f) for conv, f in zip(self.lateral_convs, feats)]
        # Top-down. mmdet upsamples to the lower level's size; with sides that are multiples of 32
        # that is exactly x2, and a fixed factor exports to one RESIZE_NEAREST_NEIGHBOR op
        for i in (2, 1):
            lat[i - 1] = lat[i - 1] + F.interpolate(lat[i], scale_factor=2.0, mode="nearest")
        inter = [conv(x) for conv, x in zip(self.fpn_convs, lat)]
        for i in (0, 1):
            inter[i + 1] = inter[i + 1] + self.downsample_convs[i](inter[i])
        return [inter[0], self.pafpn_convs[0](inter[1]), self.pafpn_convs[1](inter[2])]


class ConvBnRelu(nn.Module):
    """mmcv ConvModule with BN and ReLU (the head's convs)."""

    def __init__(self, cin: int, cout: int, k: int, groups: int = 1) -> None:
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, k, 1, k // 2, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(cout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(self.bn(self.conv(x)))


class DepthwiseSeparable(nn.Module):
    def __init__(self, cin: int, cout: int) -> None:
        super().__init__()
        self.depthwise_conv = ConvBnRelu(cin, cin, 3, groups=cin)
        self.pointwise_conv = ConvBnRelu(cin, cout, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pointwise_conv(self.depthwise_conv(x))


class Head(nn.Module):
    """One tower per stride (strides_share=False); classification and regression share it."""

    def __init__(self) -> None:
        super().__init__()
        c, h, a = NECK_CHANNELS, HEAD_CHANNELS, ANCHORS_PER_CELL
        self.convs = nn.ModuleDict({str(s): nn.Sequential(DepthwiseSeparable(c, h), DepthwiseSeparable(h, h))
                                    for s in STRIDES})
        self.cls = nn.ModuleDict({str(s): nn.Conv2d(h, a, 3, 1, 1) for s in STRIDES})
        self.reg = nn.ModuleDict({str(s): nn.Conv2d(h, 4 * a, 3, 1, 1) for s in STRIDES})

    def forward(self, feats: list[torch.Tensor]) -> tuple[torch.Tensor, ...]:
        towers = [self.convs[str(s)](f) for s, f in zip(STRIDES, feats)]
        scores = [torch.sigmoid(self.cls[str(s)](t)) for s, t in zip(STRIDES, towers)]
        boxes = [self.reg[str(s)](t) for s, t in zip(STRIDES, towers)]
        return (*scores, *boxes)


class SCRFD(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.backbone = Backbone()
        self.neck = PAFPN()
        self.head = Head()

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return self.head(self.neck(self.backbone(x)))


def _checkpoint_name_to_ours(name: str) -> str | None:
    if name.startswith(("bbox_head.stride_kps", "bbox_head.integral")):
        return None   # landmarks dropped; reg_max/DFL unused (loss_dfl=False)
    name = re.sub(r"\((\d+), \1\)", r"\1", name)
    name = name.replace("bbox_head.cls_stride_convs.", "head.convs.")
    name = name.replace("bbox_head.stride_cls.", "head.cls.").replace("bbox_head.stride_reg.", "head.reg.")
    return name


def load_checkpoint(model: SCRFD, path: str | Path) -> SCRFD:
    """InsightFace's mmdet checkpoint -> our module. Tensors only (weights_only), every one used."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    state = state.get("state_dict", state)
    ours = {}
    for name, tensor in state.items():
        mapped = _checkpoint_name_to_ours(name)
        if mapped is not None:
            ours[mapped] = tensor
    missing, unexpected = model.load_state_dict(ours, strict=False)
    if missing or unexpected:
        raise ValueError(f"SCRFD checkpoint mismatch: missing {missing}, unexpected {unexpected}")
    return model


def pretrained(cache: str | Path | None = None) -> SCRFD:
    from tools.train.weights import fetch

    return load_checkpoint(SCRFD(), fetch(WEIGHTS_URL, WEIGHTS_SHA256, "scrfd_500m_bnkps.pth", cache)).eval()


def anchor_centers(height: int, width: int, stride: int) -> torch.Tensor:
    """(H/s * W/s * A) x 2 cell corners in input pixels, ordered y, x, anchor like the outputs."""
    ys, xs = torch.meshgrid(torch.arange(height // stride), torch.arange(width // stride), indexing="ij")
    centers = torch.stack([xs, ys], dim=-1).reshape(-1, 2).float() * stride
    return centers.repeat_interleave(ANCHORS_PER_CELL, dim=0)


def flatten(outputs: tuple[torch.Tensor, ...]) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Raw outputs -> per stride, scores N x K and distances N x K x 4 (K = cells x anchors)."""
    n = len(STRIDES)
    scores = [s.permute(0, 2, 3, 1).reshape(s.shape[0], -1) for s in outputs[:n]]
    dists = [d.permute(0, 2, 3, 1).reshape(d.shape[0], -1, 4) for d in outputs[n:]]
    return scores, dists


def decode(outputs: tuple[torch.Tensor, ...], input_hw: tuple[int, int]) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Per image: boxes K x 4 (x0, y0, x1, y1, model-input pixels) and scores K, every candidate.
    Thresholding and NMS are the evaluator's (tools/train/evaluate.py), the same for every model."""
    h, w = input_hw
    scores, dists = flatten(outputs)
    boxes = []
    for stride, d in zip(STRIDES, dists):
        c = anchor_centers(h, w, stride).to(d.device)
        d = d * stride
        boxes.append(torch.cat([c - d[..., :2], c + d[..., 2:]], dim=-1))
    all_boxes, all_scores = torch.cat(boxes, dim=1), torch.cat(scores, dim=1)
    return [(all_boxes[i], all_scores[i]) for i in range(all_boxes.shape[0])]
