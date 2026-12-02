"""The detectors of the study in plain PyTorch (docs/EXPERIMENT_PLAN.md §0.1): S = SCRFD-0.5GF,
Y = YOLOv5n-0.5-face. Each module gives the network, its pretrained weights and its decoder; SPECS
gives the training and evaluation code one view of both.

Every trained, quantized and deployed graph takes RGB pixels in [0, 255] (N x 3 x H x W float). The
model's own normalisation is folded into its first convolution when the pretrained network is built
(fold_input_normalisation), so the graph starts with that convolution: the int8 input is the pixel
with the model's input scale / zero-point, and no float SUB / MUL is left in front of it (export-check,
2026-12-01). Spec.wrap still applies any normalisation that is not folded (mean 0, std 1 = none).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch
from torch import nn


class Normalised(nn.Module):
    def __init__(self, net: nn.Module, mean: float, std: float) -> None:
        super().__init__()
        self.net = net
        self.mean, self.std = mean, std

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        if self.mean == 0.0 and self.std == 1.0:
            return self.net(x)              # folded: no arithmetic in front of the first conv
        return self.net((x - self.mean) / self.std)


def fold_input_normalisation(net: nn.Module, mean: float, std: float) -> nn.Module:
    """(x - mean) / std folded into the first convolution and the BN after it: conv(W, (x - m) / s) =
    conv(W / s, x) - (m / s) * sum(W), and BN's running mean takes the constant. Exact everywhere but
    the zero-padded border when mean != 0 (padding is then pixel 0 instead of the mean); the float
    fine-tuning (float_train) trains on the folded network, so the deployed model sees what it learned."""
    modules = list(net.modules())
    conv = next(m for m in modules if isinstance(m, nn.Conv2d))
    bn = next(m for m in modules[modules.index(conv):] if isinstance(m, nn.BatchNorm2d))
    if conv.bias is not None or conv.groups != 1 or bn.num_features != conv.out_channels:
        raise ValueError("fold_input_normalisation expects a plain conv without bias followed by its BN")
    with torch.no_grad():
        delta = (mean / std) * conv.weight.sum(dim=(1, 2, 3))
        conv.weight.div_(std)
        bn.running_mean.add_(delta)
    return net


@dataclass(frozen=True)
class Spec:
    name: str                   # scrfd | yolov5n
    head: str                   # the device's decoder (manifest "head")
    mean: float
    std: float
    build: Callable[[], nn.Module]                  # pretrained network, as trained in the study
    new: Callable[[], nn.Module]                    # the same architecture, untrained (to load a checkpoint into)
    head_params: Callable[[nn.Module], dict]        # decoder parameters that travel with the weights
    decode: Callable                                # (outputs, (H, W), params) -> [(boxes, scores)] per image

    def wrap(self, net: nn.Module) -> Normalised:
        return Normalised(net, self.mean, self.std)


def _scrfd() -> Spec:
    from tools.train.models import scrfd

    return Spec("scrfd", "scrfd", 0.0, 1.0,
                lambda: fold_input_normalisation(scrfd.pretrained(), scrfd.MEAN, scrfd.STD), scrfd.SCRFD,
                lambda net: {"strides": list(scrfd.STRIDES), "anchors_per_cell": scrfd.ANCHORS_PER_CELL},
                lambda outputs, hw, params: scrfd.decode(outputs, hw))


def _yolov5n() -> Spec:
    from tools.train.models import yolov5face

    return Spec("yolov5n", "yolov5", 0.0, 1.0,
                lambda: fold_input_normalisation(yolov5face.pretrained(act="relu"), 0.0, 255.0),
                lambda: yolov5face.YOLOv5Face("relu"),
                lambda net: {"strides": list(yolov5face.STRIDES), "anchors": net.anchors.tolist()},
                lambda outputs, hw, params: yolov5face.decode(outputs, hw, torch.tensor(params["anchors"])))


SPECS: dict[str, Callable[[], Spec]] = {"scrfd": _scrfd, "yolov5n": _yolov5n}


def spec(name: str) -> Spec:
    return SPECS[name]()


def inner(model: nn.Module) -> nn.Module:
    """The network inside a Normalised wrapper (for head_params)."""
    return model.net if isinstance(model, Normalised) else model
