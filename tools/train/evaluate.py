"""The common evaluator (docs/EXPERIMENT_PLAN.md §0.2.1 rule 3): one pipeline and one set of metrics
for the float model, the simulated int8 model on the PC, and (through tools/eval/score.py) the board.

    from tools.train import evaluate
    entries = evaluate.run(evaluate.torch_runner(model, device), spec, params, ds)   # float / fake-quant
    entries = evaluate.run(evaluate.tflite_runner(path, shapes), spec, params, ds)   # int8 .tflite
    summary = evaluate.summary(entries)        # AP50 [CI], AP50:95, operating point (score.py's)

Images come from tools/train/data.py without augmentation, i.e. exactly what run_bench.py sends to
the board (letterbox 320x240, RGB565) plus the device's model letterbox. Post-processing is the
device's, as ESP-DL's detection post-processors do it (dl_detect_*_postprocessor.cpp) and as the
TFLite Micro backend repeats it: score >= SCORE_THRESHOLD; boxes mapped from the model input to
whole frame pixels ((v - border) * inv_scale, truncated); greedy NMS in score order with ESP-DL's
integer IoU (+1 pixel areas, suppress when IoU > NMS_IOU); at most MAX_DETECTIONS; boxes clipped to
the frame (limit_box). Detections are
then mapped to original image pixels and scored by tools/eval/metrics.py.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import torch

from tools.eval import metrics as m
from tools.train import data

SCORE_THRESHOLD = 0.05
NMS_IOU = 0.5
MAX_DETECTIONS = 20

Runner = Callable[[torch.Tensor], tuple[torch.Tensor, ...]]     # uint8 N x 3 x H x W -> outputs (NCHW float)


def to_frame_pixels(boxes: np.ndarray, to_input) -> np.ndarray:
    """Model-input boxes -> frame pixels, truncated like ESP-DL's (int) casts."""
    inv_x, inv_y = 1.0 / to_input.scale, 1.0 / to_input.sy
    out = np.empty_like(boxes)
    out[:, [0, 2]] = (boxes[:, [0, 2]] - to_input.pad_x) * inv_x
    out[:, [1, 3]] = (boxes[:, [1, 3]] - to_input.pad_y) * inv_y
    return np.trunc(out)


def espdl_nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float, top_k: int) -> list[int]:
    """DetectPostprocessor::nms(): greedy in score order (stable for ties, as the sorted insert),
    integer boxes with +1 areas, suppress when IoU > threshold, keep at most top_k."""
    order = list(np.argsort(-scores, kind="stable"))
    kept: list[int] = []
    while order and len(kept) < top_k:
        i = order.pop(0)
        kept.append(i)
        bx = boxes[i]
        area = (bx[2] - bx[0] + 1) * (bx[3] - bx[1] + 1)
        rest = []
        for j in order:
            o = boxes[j]
            iw = min(bx[2], o[2]) - max(bx[0], o[0]) + 1
            ih = min(bx[3], o[3]) - max(bx[1], o[1]) + 1
            if iw > 0 and ih > 0:
                inter = iw * ih
                if inter / (area + (o[2] - o[0] + 1) * (o[3] - o[1] + 1) - inter) > iou_threshold:
                    continue
            rest.append(j)
        order = rest
    return kept


def postprocess(boxes: torch.Tensor, scores: torch.Tensor, to_input) -> tuple[np.ndarray, np.ndarray]:
    """Model-input candidates -> the device's detections, in frame pixels."""
    keep = (scores >= SCORE_THRESHOLD).numpy()
    b = to_frame_pixels(boxes.numpy()[keep].astype(np.float64), to_input)
    s = scores.numpy()[keep]
    kept = espdl_nms(b, s, NMS_IOU, MAX_DETECTIONS)
    # DetectPostprocessor::get_result -> result_t::limit_box: clip to the frame after NMS
    b = b[kept]
    b[:, [0, 2]] = np.clip(b[:, [0, 2]], 0, to_input.width - 1)
    b[:, [1, 3]] = np.clip(b[:, [1, 3]], 0, to_input.height - 1)
    return b, s[kept]


def torch_runner(model: torch.nn.Module, device: str) -> Runner:
    def run(images: torch.Tensor) -> tuple[torch.Tensor, ...]:
        with torch.no_grad():
            return tuple(o.float().cpu() for o in model(images.to(device).float()))
    return run


def tflite_runner(path, output_shapes: list[tuple[int, ...]]) -> Runner:
    """The int8 .tflite with TFLite's reference kernels (BUILTIN_REF), which the device's ESP-NN kernels
    match: input pixels quantized with the model's input scale / zero-point, outputs dequantized and
    returned NCHW in the PyTorch model's order. output_shapes: the PyTorch outputs' shapes (NCHW,
    batch 1); each is matched to the one interpreter output with that NHWC shape, as in smoke_tflm."""
    from ai_edge_litert.interpreter import Interpreter, OpResolverType

    interp = Interpreter(model_path=str(path), experimental_op_resolver_type=OpResolverType.BUILTIN_REF)
    interp.allocate_tensors()
    inp = interp.get_input_details()[0]
    outs = interp.get_output_details()
    order = []
    for n, c, h, w in output_shapes:
        match = [j for j, d in enumerate(outs) if tuple(d["shape"]) == (1, h, w, c)]
        if len(match) != 1:
            raise ValueError(f"{path}: {len(match)} outputs of shape {(1, h, w, c)}")
        order.append(match[0])

    def run(images: torch.Tensor) -> tuple[torch.Tensor, ...]:
        results = [[] for _ in order]
        scale, zp = inp["quantization"]
        for image in images:
            x = image.permute(1, 2, 0).numpy().astype(np.float32)[None]
            # Round half away from zero (TFLite's and the device's rounding; pixels are >= 0)
            q = np.clip(np.floor(x / scale + 0.5) + zp, -128, 127).astype(np.int8) if inp["dtype"] == np.int8 else x
            interp.set_tensor(inp["index"], q)
            interp.invoke()
            for k, j in enumerate(order):
                d = outs[j]
                y = interp.get_tensor(d["index"]).astype(np.float32)
                if d["dtype"] == np.int8:
                    s, z = d["quantization"]
                    y = (y - z) * s
                results[k].append(torch.from_numpy(y).permute(0, 3, 1, 2))
        return tuple(torch.cat(r) for r in results)
    return run


def run(runner: Runner, decode: Callable, params: dict, ds: data.Faces, batch: int = 32,
        workers: int = 4) -> list[m.Entry]:
    """Detections for every image of ds (no augmentation) as score.py entries (original pixels)."""
    assert not ds.augment, "evaluation never augments"
    entries = []
    hw = (ds.input_wh[1], ds.input_wh[0])
    for images, targets in data.loader(ds, batch, shuffle=False, workers=workers):
        outputs = runner(images)
        for (boxes, scores), t in zip(decode(outputs, hw, params), targets):
            frame_boxes, frame_scores = postprocess(boxes.float().cpu(), scores.float().cpu(), t.to_input)
            dets = [(t.to_frame.to_original(list(b)), float(s)) for b, s in zip(frame_boxes, frame_scores)]
            entries.append(m.Entry(t.key, dets, [list(b) for b in t.gt_original], t.to_frame.scale))
    return entries


def wider_val(runner: Runner, decode: Callable, params: dict, root, input_wh: tuple[int, int],
              batch: int = 32, workers: int = 4, limit: int | None = None) -> dict:
    """Full WIDER val (data/wider_val, §0.2.1 rule 4) through the device pipeline: the official
    Easy / Medium / Hard AP (tools/eval/widerface.py) on all 3,226 images and on the A-test-filter
    subset, and our AP50 (score.py's metric) on that subset."""
    import json
    from pathlib import Path

    from tools.eval import widerface

    root = Path(root)
    gt = widerface.load_gt(root / "gt.json")
    keys = sorted(gt)[:limit] if limit else sorted(gt)
    subset = set(json.loads((root / "a_test_filter.json").read_text()))
    ds = data.Faces(root, [], input_wh, augment=False, gt={f"{k}.jpg": gt[k]["boxes"] for k in keys})
    entries = run(runner, decode, params, ds, batch, workers)
    preds = {e.key.removesuffix(".jpg"): np.array([[*b, s] for b, s in e.dets]).reshape(-1, 5) for e in entries}
    filtered = [k for k in keys if k in subset]
    # Our AP50 on the subset scores the A-test way: every face of a filtered image counts
    ours = [e for e in entries if e.key.removesuffix(".jpg") in subset]
    return {"images": len(keys), "a_test_filter_images": len(filtered),
            "official_all": widerface.evaluate(preds, gt, keys),
            "official_a_test_filter": widerface.evaluate(preds, gt, filtered) if filtered else None,
            "ap50_a_test_filter": ap50(ours) if ours else None}


def ap50(entries: list[m.Entry]) -> float:
    return m.average_precision(entries, 0.5)


def summary(entries: list[m.Entry], threshold: float | None = None, chosen_on: str = "test",
            bootstrap: int = 1000) -> dict:
    """score.py's summary: AP50 with bootstrap CI, AP50:95, operating point at the threshold (default:
    the lowest with FP/frame <= 0.05 on these entries, flagged as chosen on them)."""
    from tools.eval.score import summarise

    if threshold is None:
        threshold = m.operating_threshold(entries)
    return summarise(entries, threshold, chosen_on, bootstrap)
