"""YOLOv5n-0.5-face (deepcam-cn/yolov5-face `yolov5n-0.5`) in plain PyTorch, landmarks dropped (§0.1, Y-*).

    from tools.train.models import yolov5face
    model = yolov5face.pretrained(act="relu")      # the study's variant (SiLU -> ReLU, §0.3.5)
    model = yolov5face.pretrained(act="silu")      # as published, for the port check
    outputs = model(x)                             # x: N x 3 x H x W RGB, normalised by normalise()
    boxes, scores = yolov5face.decode(outputs, (H, W), model.anchors)[i]

Architecture as in the checkpoint: StemBlock, ShuffleNetV2 stages (1+3, 1+7, 1+3 blocks), YOLOv5
PAN neck with C3 blocks, Detect with 3 anchors per level at strides 8, 16, 32. Module indices
(model.0 ... model.21) mirror the original so its weights load by name.

The official checkpoint pickles the whole model, so it is read with torch's weights-only loader:
the repo's classes are replaced by empty stand-ins and only tensors are kept (no code from the file
runs). tests/test_yolov5face.py checks the forward pass against the original module tree.

Outputs, per stride 8, 16, 32: N x 18 x H/s x W/s, after the sigmoid; for anchor a, channels
6a..6a+5 are x, y, w, h, objectness, face (YOLOv5's encoding, decoded by decode()). Input sides
must be multiples of 32.
"""
from __future__ import annotations

import codecs
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

WEIGHTS_URL = "https://drive.usercontent.google.com/download?id=1XJ8w55Y9Po7Y5WP4X1Kg1a77ok2tL_KY&export=download&confirm=t"
WEIGHTS_SHA256 = "9f7cdbcf5cd63f454c47b18e7400a69630b96a01efb7559367e91b6e962ad3bd"
# Published WIDER FACE val AP (Easy / Medium / Hard) of yolov5n-0.5 at 640, the port check's target
PUBLISHED_AP = (90.76, 88.12, 73.82)

STRIDES = (8, 16, 32)
ANCHORS_PER_CELL = 3
# The published anchors (w, h in input pixels) per stride; float_train re-fits them to A-train
ANCHORS = ((4, 5, 8, 10, 13, 16), (23, 29, 43, 55, 73, 105), (146, 217, 231, 300, 335, 433))
OUTPUTS_PER_ANCHOR = 6          # x, y, w, h, objectness, face
ORIGINAL_PER_ANCHOR = 16        # + 10 landmark values, between objectness and the class
KEPT_CHANNELS = (0, 1, 2, 3, 4, 15)
ACTIVATIONS = {"silu": nn.SiLU, "relu": nn.ReLU}


def normalise(x: torch.Tensor) -> torch.Tensor:
    """RGB in [0, 255] -> the model's input."""
    return x / 255.0


class Conv(nn.Module):
    def __init__(self, c1: int, c2: int, k: int = 1, s: int = 1, act: str = "relu") -> None:
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, k // 2, bias=False)
        self.bn = nn.BatchNorm2d(c2, eps=1e-3, momentum=0.03)
        self.act = ACTIVATIONS[act]()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class StemBlock(nn.Module):
    def __init__(self, c1: int, c2: int, act: str) -> None:
        super().__init__()
        self.stem_1 = Conv(c1, c2, 3, 2, act)
        self.stem_2a = Conv(c2, c2 // 2, 1, 1, act)
        self.stem_2b = Conv(c2 // 2, c2, 3, 2, act)
        # The original uses ceil_mode=True; on the even maps of multiple-of-32 inputs it is the same,
        # and without it TFLite needs no PAD in front of the pool (export-check, 2026-12-01)
        self.stem_2p = nn.MaxPool2d(kernel_size=2, stride=2)
        self.stem_3 = Conv(c2 * 2, c2, 1, 1, act)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s1 = self.stem_1(x)
        return self.stem_3(torch.cat((self.stem_2b(self.stem_2a(s1)), self.stem_2p(s1)), 1))


def channel_shuffle(x: torch.Tensor) -> torch.Tensor:
    # Two groups: interleave the halves. Written with reshape/transpose like the original
    n, c, h, w = x.shape
    return x.reshape(n, 2, c // 2, h, w).transpose(1, 2).reshape(n, c, h, w)


class ShuffleV2Block(nn.Module):
    def __init__(self, inp: int, oup: int, stride: int, act: str) -> None:
        super().__init__()
        self.stride = stride
        bf = oup // 2
        a = ACTIVATIONS[act]
        if stride > 1:
            self.branch1 = nn.Sequential(nn.Conv2d(inp, inp, 3, stride, 1, groups=inp, bias=False),
                                         nn.BatchNorm2d(inp, eps=1e-3, momentum=0.03),
                                         nn.Conv2d(inp, bf, 1, bias=False), nn.BatchNorm2d(bf, eps=1e-3, momentum=0.03),
                                         a())
        else:
            self.branch1 = nn.Sequential()
        self.branch2 = nn.Sequential(nn.Conv2d(inp if stride > 1 else bf, bf, 1, bias=False),
                                     nn.BatchNorm2d(bf, eps=1e-3, momentum=0.03), a(),
                                     nn.Conv2d(bf, bf, 3, stride, 1, groups=bf, bias=False),
                                     nn.BatchNorm2d(bf, eps=1e-3, momentum=0.03),
                                     nn.Conv2d(bf, bf, 1, bias=False), nn.BatchNorm2d(bf, eps=1e-3, momentum=0.03), a())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.stride == 1:
            x1, x2 = x.chunk(2, dim=1)
            out = torch.cat((x1, self.branch2(x2)), dim=1)
        else:
            out = torch.cat((self.branch1(x), self.branch2(x)), dim=1)
        return channel_shuffle(out)


class Bottleneck(nn.Module):
    """C3's inner block; no shortcut anywhere in this model."""

    def __init__(self, c: int, act: str) -> None:
        super().__init__()
        self.cv1 = Conv(c, c, 1, 1, act)
        self.cv2 = Conv(c, c, 3, 1, act)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.cv2(self.cv1(x))


class C3(nn.Module):
    def __init__(self, c1: int, c2: int, act: str) -> None:
        super().__init__()
        c = c2 // 2
        self.cv1 = Conv(c1, c, 1, 1, act)
        self.cv2 = Conv(c1, c, 1, 1, act)
        self.cv3 = Conv(2 * c, c2, 1, 1, act)
        self.m = nn.Sequential(Bottleneck(c, act))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.cv3(torch.cat((self.m(self.cv1(x)), self.cv2(x)), 1))


class Detect(nn.Module):
    def __init__(self, c: int) -> None:
        super().__init__()
        self.m = nn.ModuleList(nn.Conv2d(c, ANCHORS_PER_CELL * OUTPUTS_PER_ANCHOR, 1) for _ in STRIDES)


def stage(inp: int, oup: int, blocks: int, act: str) -> nn.Sequential:
    return nn.Sequential(*[ShuffleV2Block(oup, oup, 1, act) for _ in range(blocks)])


class YOLOv5Face(nn.Module):
    def __init__(self, act: str = "relu") -> None:
        super().__init__()
        self.act = act
        layers = [
            StemBlock(3, 16, act),                                  # 0  /4
            ShuffleV2Block(16, 64, 2, act), stage(64, 64, 3, act),  # 1-2  /8, P3
            ShuffleV2Block(64, 128, 2, act), stage(128, 128, 7, act),   # 3-4  /16, P4
            ShuffleV2Block(128, 256, 2, act), stage(256, 256, 3, act),  # 5-6  /32, P5
            Conv(256, 64, 1, 1, act), nn.Identity(), nn.Identity(), C3(192, 64, act),   # 7-10
            Conv(64, 64, 1, 1, act), nn.Identity(), nn.Identity(), C3(128, 64, act),    # 11-14
            Conv(64, 64, 3, 2, act), nn.Identity(), C3(128, 64, act),                   # 15-17
            Conv(64, 64, 3, 2, act), nn.Identity(), C3(128, 64, act),                   # 18-20
            Detect(64),                                                                 # 21
        ]
        self.model = nn.ModuleList(layers)    # Upsample / Concat (no weights) are in forward()
        self.register_buffer("anchors", torch.tensor(ANCHORS, dtype=torch.float32).view(3, 3, 2))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        m = self.model
        p3 = m[2](m[1](m[0](x)))
        p4 = m[4](m[3](p3))
        x7 = m[7](m[6](m[5](p4)))
        x10 = m[10](torch.cat((F.interpolate(x7, scale_factor=2.0, mode="nearest"), p4), 1))
        x11 = m[11](x10)
        x14 = m[14](torch.cat((F.interpolate(x11, scale_factor=2.0, mode="nearest"), p3), 1))
        x17 = m[17](torch.cat((m[15](x14), x11), 1))
        x20 = m[20](torch.cat((m[18](x17), x7), 1))
        return tuple(torch.sigmoid(conv(f)) for conv, f in zip(m[21].m, (x14, x17, x20)))


# --- The official checkpoint -----------------------------------------------------------------

def _stub(module: str, name: str) -> type:
    return type(name, (nn.Module,), {"__module__": module, "__qualname__": name})


def read_original(path: str | Path) -> nn.Module:
    """The pickled yolov5-face model as a module tree of stand-ins (no forward of their own; the
    torch layers inside are real), via the weights-only loader."""
    stubs = [_stub("models.common", n) for n in ("Bottleneck", "C3", "Concat", "Conv", "ShuffleV2Block", "StemBlock")]
    stubs += [_stub("models.yolo", n) for n in ("Detect", "Model")]
    allowed = stubs + [nn.SiLU, nn.BatchNorm2d, nn.ModuleList, nn.Sequential, nn.Conv2d, nn.MaxPool2d, nn.Upsample,
                       set, codecs.encode, (np._core.multiarray._reconstruct, "numpy.core.multiarray._reconstruct"),
                       np.ndarray, np.dtype, type(np.dtype("float64")), type(np.dtype("float32")),
                       type(np.dtype("int64"))]
    with torch.serialization.safe_globals(allowed):
        return torch.load(path, map_location="cpu", weights_only=True)["model"].float()


def read_checkpoint(path: str | Path) -> dict[str, torch.Tensor]:
    return {k: v.float() for k, v in read_original(path).state_dict().items()}


def load_original(model: YOLOv5Face, state: dict[str, torch.Tensor]) -> YOLOv5Face:
    """Original names -> ours: identical except Detect, which keeps 6 of each anchor's 16 rows."""
    rows = [a * ORIGINAL_PER_ANCHOR + c for a in range(ANCHORS_PER_CELL) for c in KEPT_CHANNELS]
    ours = {}
    for name, tensor in state.items():
        if name.startswith("model.21.") and name.rsplit(".", 1)[-1] in ("weight", "bias"):
            tensor = tensor[rows]
        elif name.startswith("model.21.") and not name.startswith("model.21.m."):
            continue    # anchors / anchor_grid buffers: ours is model.anchors in pixels
        ours[name] = tensor
    missing, unexpected = model.load_state_dict(ours, strict=False)
    missing = [k for k in missing if k != "anchors"]
    if missing or unexpected:
        raise ValueError(f"YOLOv5-face checkpoint mismatch: missing {missing}, unexpected {unexpected}")
    return model


def pretrained(act: str = "relu", cache: str | Path | None = None) -> YOLOv5Face:
    """Published weights. With act="relu" the SiLU weights are kept as they are and the network must
    be fine-tuned (float_train) before it is any good: the swap invalidates the activations."""
    from tools.train.weights import fetch

    path = fetch(WEIGHTS_URL, WEIGHTS_SHA256, "yolov5n-0.5-face.pt", cache)
    return load_original(YOLOv5Face(act), read_checkpoint(path)).eval()


# --- Decoding --------------------------------------------------------------------------------

def grid(h: int, w: int, stride: int) -> torch.Tensor:
    ys, xs = torch.meshgrid(torch.arange(h // stride), torch.arange(w // stride), indexing="ij")
    return torch.stack([xs, ys], dim=-1).float()          # H/s x W/s x 2 (x, y)


def flatten(outputs: tuple[torch.Tensor, ...]) -> list[torch.Tensor]:
    """Per stride: N x H/s x W/s x A x 6, i.e. ordered y, x, anchor."""
    return [o.reshape(o.shape[0], ANCHORS_PER_CELL, OUTPUTS_PER_ANCHOR, *o.shape[2:]).permute(0, 3, 4, 1, 2)
            for o in outputs]


def decode(outputs: tuple[torch.Tensor, ...], input_hw: tuple[int, int],
           anchors: torch.Tensor) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Per image: boxes K x 4 (x0, y0, x1, y1, model-input pixels) and scores K = objectness x face,
    every candidate. anchors: 3 x 3 x 2 (stride, anchor, w/h) in input pixels."""
    h, w = input_hw
    boxes, scores = [], []
    for i, (stride, y) in enumerate(zip(STRIDES, flatten(outputs))):
        g = grid(h, w, stride).to(y.device)[None, :, :, None, :]
        xy = (y[..., 0:2] * 2 - 0.5 + g) * stride
        wh = (y[..., 2:4] * 2) ** 2 * anchors[i].to(y.device)
        b = torch.cat([xy - wh / 2, xy + wh / 2], dim=-1)
        boxes.append(b.reshape(b.shape[0], -1, 4))
        scores.append((y[..., 4] * y[..., 5]).reshape(y.shape[0], -1))
    all_boxes, all_scores = torch.cat(boxes, dim=1), torch.cat(scores, dim=1)
    return [(all_boxes[i], all_scores[i]) for i in range(all_boxes.shape[0])]
