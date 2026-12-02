"""Port check (docs/EXPERIMENT_PLAN.md §0.3.6, §0.2.1 rule 5): a ported model, with its starting
weights, must reproduce its published WIDER FACE val AP (Easy / Medium / Hard) within one point
before anything is trained or quantized. Otherwise the conversion, not quantization, loses accuracy.

    python tools/aws/tasks.py run port-check --wait                    # every ported model, Fargate
    python -m tools.train.port_check --model scrfd --limit 200         # locally, a quick look

Each model is run under its own published test protocol (input size, padding, score threshold,
NMS), not the study's evaluator, because the target numbers were measured that way. Reads
data/wider_val/ (tools/data/build_wider_val.py). float_train.py calls check() as its first step.
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import torch

from tools.eval import widerface
from tools.train import env

TOLERANCE = 1.0   # AP points


@dataclass(frozen=True)
class Protocol:
    """A model's published WIDER test settings."""
    layout: str               # "mmdet": long side -> size, pad bottom-right to size x size (SCRFD);
                              # "yolo": letterbox into size x size, centred, padded only to a multiple of 64
    size: int
    pad_value: float          # in pixels, before normalisation
    score_threshold: float
    nms_iou: float
    round_boxes: bool         # yolov5-face rounds the final boxes to whole pixels


@dataclass(frozen=True)
class Port:
    name: str
    build: Callable[[], torch.nn.Module]                    # pretrained weights, eval mode
    normalise: Callable[[torch.Tensor], torch.Tensor]       # RGB 0-255 -> model input
    decode: Callable                                        # (model, outputs, (H, W)) -> [(boxes, scores)]
    published: tuple[float, float, float]                   # Easy, Medium, Hard
    protocol: Protocol


def ports() -> dict[str, Port]:
    from tools.train.models import scrfd, yolov5face

    return {
        # configs/scrfd/scrfd_500m_bnkps.py test_pipeline + test_cfg, tools/test_widerface.py --mode 0.
        # mmdet pads after Normalize with 0, i.e. 127.5 in pixels
        "scrfd": Port("scrfd", scrfd.pretrained, scrfd.normalise,
                      lambda model, out, hw: scrfd.decode(out, hw), scrfd.PUBLISHED_AP,
                      Protocol("mmdet", 640, 127.5, score_threshold=0.02, nms_iou=0.45, round_boxes=False)),
        # test_widerface.py: --img-size 640, letterbox (auto, 114), --conf-thres 0.02, --iou-thres 0.5, SiLU
        "yolov5n": Port("yolov5n", lambda: yolov5face.pretrained(act="silu"), yolov5face.normalise,
                        lambda model, out, hw: yolov5face.decode(out, hw, model.anchors), yolov5face.PUBLISHED_AP,
                        Protocol("yolo", 640, 114.0, score_threshold=0.02, nms_iou=0.5, round_boxes=True)),
    }


@dataclass(frozen=True)
class Placement:
    """Where the image went in the input: input = original * scale + offset; valid region for clipping."""
    scale_x: float
    scale_y: float
    offset_x: float
    offset_y: float
    clip_w: float             # boxes are clipped to [0, clip] in this space
    clip_h: float
    clip_in_input: bool       # mmdet clips in the resized image, yolov5 in the original


def prepare(path: Path, protocol: Protocol, normalise) -> tuple[torch.Tensor, Placement]:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    size = protocol.size
    if protocol.layout == "mmdet":
        scale = size / max(h, w)
        nw, nh = int(w * scale + 0.5), int(h * scale + 0.5)          # mmcv rescale_size
        ph, pw, top, left = size, size, 0, 0
    else:
        r = min(size / h, size / w)
        nw, nh = int(round(w * r)), int(round(h * r))
        dw, dh = (size - nw) % 64 / 2, (size - nh) % 64 / 2          # letterbox(auto=True)
        top, left = int(round(dh - 0.1)), int(round(dw - 0.1))
        ph, pw = nh + top + int(round(dh + 0.1)), nw + left + int(round(dw + 0.1))
    resized = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR) if (nw, nh) != (w, h) else rgb
    canvas = np.full((ph, pw, 3), protocol.pad_value, dtype=np.float32)
    canvas[top:top + nh, left:left + nw] = resized
    x = normalise(torch.from_numpy(canvas).permute(2, 0, 1))
    if protocol.layout == "mmdet":
        return x, Placement(nw / w, nh / h, 0, 0, nw, nh, True)
    gain = min(ph / h, pw / w)                                        # scale_coords
    return x, Placement(gain, gain, (pw - w * gain) / 2, (ph - h * gain) / 2, w, h, False)


def to_original(boxes: torch.Tensor, p: Placement, round_boxes: bool) -> torch.Tensor:
    if p.clip_in_input:
        boxes = torch.stack([boxes[:, 0].clamp(0, p.clip_w), boxes[:, 1].clamp(0, p.clip_h),
                             boxes[:, 2].clamp(0, p.clip_w), boxes[:, 3].clamp(0, p.clip_h)], dim=1)
    boxes = (boxes - torch.tensor([p.offset_x, p.offset_y] * 2)) / torch.tensor([p.scale_x, p.scale_y] * 2)
    if not p.clip_in_input:
        boxes = torch.stack([boxes[:, 0].clamp(0, p.clip_w), boxes[:, 1].clamp(0, p.clip_h),
                             boxes[:, 2].clamp(0, p.clip_w), boxes[:, 3].clamp(0, p.clip_h)], dim=1)
    return boxes.round() if round_boxes else boxes


class Images(torch.utils.data.Dataset):
    def __init__(self, root: Path, keys: list[str], protocol: Protocol, normalise) -> None:
        self.root, self.keys, self.protocol, self.normalise = root, keys, protocol, normalise

    def __len__(self) -> int:
        return len(self.keys)

    def __getitem__(self, i: int):
        x, placement = prepare(self.root / "images" / f"{self.keys[i]}.jpg", self.protocol, self.normalise)
        return x, placement, i


def as_list(items: list) -> list:
    return items


def predict(port: Port, root: Path, keys: list[str], device: str, batch: int = 16, workers: int = 4) -> dict:
    from torchvision.ops import nms

    model = port.build().to(device).eval()
    loader = torch.utils.data.DataLoader(Images(root, keys, port.protocol, port.normalise), batch_size=batch,
                                         num_workers=workers, collate_fn=as_list)
    preds = {}
    with torch.no_grad():
        for items in loader:
            # Inputs of one shape run as a batch
            by_shape: dict[tuple, list] = {}
            for item in items:
                by_shape.setdefault(tuple(item[0].shape), []).append(item)
            for group in by_shape.values():
                x = torch.stack([it[0] for it in group]).to(device)
                for (boxes, scores), (_, placement, i) in zip(port.decode(model, model(x), tuple(x.shape[2:])), group):
                    keep = scores > port.protocol.score_threshold
                    boxes, scores = boxes[keep], scores[keep]
                    keep = nms(boxes, scores, port.protocol.nms_iou)
                    boxes = to_original(boxes[keep].cpu(), placement, port.protocol.round_boxes)
                    preds[keys[i]] = torch.cat([boxes, scores[keep].cpu()[:, None]], dim=1).numpy()
    return preds


def check(name: str, root: Path, device: str, limit: int | None = None) -> dict:
    port = ports()[name]
    gt = widerface.load_gt(root / "gt.json")
    keys = sorted(gt)[:limit] if limit else sorted(gt)
    started = time.time()
    preds = predict(port, root, keys, device)
    ap = widerface.evaluate(preds, gt, keys)
    ours = tuple(round(ap[s] * 100, 2) for s in widerface.SETTINGS)
    gaps = tuple(round(o - p, 2) for o, p in zip(ours, port.published))
    return {
        "model": name, "images": len(keys), "device": device, "seconds": round(time.time() - started, 1),
        "protocol": port.protocol.__dict__,
        "ap": dict(zip(widerface.SETTINGS, ours)), "published": dict(zip(widerface.SETTINGS, port.published)),
        "gap": dict(zip(widerface.SETTINGS, gaps)), "tolerance": TOLERANCE,
        # Only the full set is comparable with the published numbers
        "ok": None if limit else all(abs(g) <= TOLERANCE for g in gaps),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", action="append", help="port to check (default: all)")
    parser.add_argument("--limit", type=int, help="first N images only (no pass/fail)")
    args = parser.parse_args()

    env.preflight()
    root = env.input_dir("wider_val")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    report = {"run": env.run_info(), "checks": []}
    for name in args.model or list(ports()):
        result = check(name, root, device, args.limit)
        report["checks"].append(result)
        print(f"{name}: AP {result['ap']} vs published {result['published']} -> gap {result['gap']}: "
              f"{'OK' if result['ok'] else 'FAIL' if result['ok'] is False else 'partial set, no verdict'}", flush=True)
    text = json.dumps(report, indent=2)
    (env.output_dir() / "port_check.json").write_text(text)
    if any(c["ok"] is False for c in report["checks"]):
        raise SystemExit("port-check: a port is more than one AP point off its published numbers")


if __name__ == "__main__":
    main()
