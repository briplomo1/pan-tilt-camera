"""ESPDet-Pico (Espressif esp-detection) outputs, decoded as ESP-DL's ESPDetPostProcessor does
(dl_detect_espdet_postprocessor.cpp), for every P row: float (PyTorch), simulated int8 (ESP-PPQ) and,
on the board, ESP-DL itself.

The exported graph (esp-detection deploy/export.py: ESPDetect.export_onnx_forward) has six outputs,
box0, score0, box1, score1, box2, score2 at strides 8, 16, 32: box N x 4 x H x W, the left, top,
right, bottom distances in stride units from the cell centre ((x + 0.5) * stride; reg_max 1, no DFL),
and score N x 1 x H x W logits. Input: RGB / 255 (ESP-DL ImagePreprocessor mean 0, std 255).
"""
from __future__ import annotations

import copy
import os
import sys
import types
from pathlib import Path

import torch

STRIDES = (8, 16, 32)
MEAN, STD = 0.0, 255.0
OUTPUT_NAMES = ("box0", "score0", "box1", "score1", "box2", "score2")


def esp_detection_dir() -> Path:
    """esp-detection's checkout: /opt/esp-detection in the esp image, build/src/esp-detection locally."""
    default = Path(__file__).resolve().parents[3] / "build" / "src" / "esp-detection"
    return Path(os.environ.get("ESP_DETECTION_DIR", default))


def use_esp_detection() -> None:
    """Make esp-detection importable and register its blocks with Ultralytics' model parser."""
    path = str(esp_detection_dir())
    if path not in sys.path:
        sys.path.insert(0, path)
    import ultralytics.nn.tasks as tasks
    from nn.esp_tasks import custom_parse_model

    tasks.parse_model = custom_parse_model


def export_form(model: torch.nn.Module) -> torch.nn.Module:
    """A copy of an Ultralytics ESPDet model that returns the six raw outputs, as exported."""
    use_esp_detection()
    from nn.modules import ESPDetect

    m = copy.deepcopy(model).float().eval()
    for module in m.modules():
        if isinstance(module, ESPDetect):
            module.forward = types.MethodType(ESPDetect.export_onnx_forward, module)
    return m


def decode(outputs: tuple[torch.Tensor, ...], input_hw: tuple[int, int], params: dict | None = None):
    """Per image: boxes K x 4 (x0, y0, x1, y1, model-input pixels) and scores K (sigmoid of the logits)."""
    boxes, scores = [], []
    for i, stride in enumerate(STRIDES):
        box, score = outputs[2 * i].float(), outputs[2 * i + 1].float()
        n, _, h, w = box.shape
        ys, xs = torch.meshgrid(torch.arange(h, device=box.device), torch.arange(w, device=box.device), indexing="ij")
        centers = (torch.stack([xs, ys], -1).reshape(-1, 2).float() + 0.5) * stride        # (H*W) x 2
        d = box.permute(0, 2, 3, 1).reshape(n, -1, 4) * stride
        boxes.append(torch.cat([centers - d[..., :2], centers + d[..., 2:]], -1))
        scores.append(torch.sigmoid(score.permute(0, 2, 3, 1).reshape(n, -1)))
    all_boxes, all_scores = torch.cat(boxes, 1), torch.cat(scores, 1)
    return [(all_boxes[i], all_scores[i]) for i in range(all_boxes.shape[0])]


def torch_runner(model: torch.nn.Module, device: str):
    """uint8 RGB N x 3 x H x W -> the six outputs (the evaluator's Runner)."""
    m = export_form(model).to(device)

    def run(images: torch.Tensor) -> tuple[torch.Tensor, ...]:
        with torch.no_grad():
            return tuple(o.float().cpu() for o in m((images.to(device).float() - MEAN) / STD))
    return run
