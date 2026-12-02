"""The official WIDER FACE val evaluation (eval_tools/evaluation.m), in numpy, for the port check
(docs/EXPERIMENT_PLAN.md §0.3.6) and the simulated int8 AP on full WIDER val (§0.2.1 rule 4).

    from tools.eval import widerface
    gt = widerface.load_gt(data / "gt.json")
    ap = widerface.evaluate(preds, gt)        # {"easy": 0.9097, "medium": ..., "hard": ...}

preds: {"<event>/<name>": N x 5 array of x0, y0, x1, y1, score in original pixels}. Every image of
the ground truth counts; a missing key is an image with no detections.

Same arithmetic as the MATLAB code: scores normalised over the whole set, 1,000 thresholds, a face
outside the setting's list is ignored (matching it is neither a hit nor a false positive), IoU with
the +1 pixel convention, VOC all-point AP.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

SETTINGS = ("easy", "medium", "hard")
THRESHOLDS = 1000
IOU = 0.5


def load_gt(path: str | Path) -> dict[str, dict]:
    return json.loads(Path(path).read_text())


def overlaps(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """IoU, len(pred) x len(gt), boxes x0, y0, x1, y1 with the +1 pixel convention."""
    iw = np.minimum(pred[:, None, 2], gt[None, :, 2]) - np.maximum(pred[:, None, 0], gt[None, :, 0]) + 1
    ih = np.minimum(pred[:, None, 3], gt[None, :, 3]) - np.maximum(pred[:, None, 1], gt[None, :, 1]) + 1
    inter = np.clip(iw, 0, None) * np.clip(ih, 0, None)
    area_p = (pred[:, 2] - pred[:, 0] + 1) * (pred[:, 3] - pred[:, 1] + 1)
    area_g = (gt[:, 2] - gt[:, 0] + 1) * (gt[:, 3] - gt[:, 1] + 1)
    return np.where(inter > 0, inter / (area_p[:, None] + area_g[None, :] - inter), 0.0)


def image_eval(pred: np.ndarray, gt: np.ndarray, counted: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """pred sorted by score, descending. Returns, per prediction, the faces recalled so far and
    whether it is a proposal (1) or matched an ignored face (-1)."""
    recall = np.zeros(len(gt))
    proposal = np.ones(len(pred))
    pred_recall = np.zeros(len(pred))
    iou = overlaps(pred[:, :4], gt)
    for h in range(len(pred)):
        j = int(iou[h].argmax())
        if iou[h, j] >= IOU:
            if counted[j] == 0:
                recall[j] = -1
                proposal[h] = -1
            elif recall[j] == 0:
                recall[j] = 1
        pred_recall[h] = np.count_nonzero(recall == 1)
    return pred_recall, proposal


def image_pr(scores: np.ndarray, proposal: np.ndarray, pred_recall: np.ndarray) -> np.ndarray:
    """THRESHOLDS x (proposals, recalled faces) at thresholds 1 - (t + 1) / THRESHOLDS."""
    thresholds = 1 - (np.arange(THRESHOLDS) + 1) / THRESHOLDS
    # scores are sorted descending: the last index with score >= threshold
    last = np.searchsorted(-scores, -thresholds, side="right") - 1
    proposals = np.cumsum(proposal == 1)
    out = np.zeros((THRESHOLDS, 2))
    hit = last >= 0
    out[hit, 0] = proposals[last[hit]]
    out[hit, 1] = pred_recall[last[hit]]
    return out


def voc_ap(recall: np.ndarray, precision: np.ndarray) -> float:
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([0.0], precision, [0.0]))
    for i in range(len(mpre) - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])
    i = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[i + 1] - mrec[i]) * mpre[i + 1]))


def normalise_scores(preds: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    scores = [p[:, 4] for p in preds.values() if len(p)]
    if not scores:
        return preds
    lo, hi = float(min(s.min() for s in scores)), float(max(s.max() for s in scores))
    out = {}
    for key, p in preds.items():
        p = np.array(p, dtype=float).reshape(-1, 5)
        p[:, 4] = (p[:, 4] - lo) / (hi - lo) if hi > lo else 1.0
        out[key] = p[np.argsort(-p[:, 4], kind="stable")]
    return out


def evaluate(preds: dict[str, np.ndarray], gt: dict[str, dict], keys: list[str] | None = None) -> dict[str, float]:
    """AP per setting. keys restricts the images (e.g. the A-test filter); default: all of them."""
    keys = list(gt) if keys is None else keys
    preds = normalise_scores({k: np.asarray(preds.get(k, np.zeros((0, 5))), dtype=float).reshape(-1, 5) for k in keys})
    result = {}
    for setting in SETTINGS:
        curve = np.zeros((THRESHOLDS, 2))
        faces = 0
        for key in keys:
            entry = gt[key]
            boxes = np.asarray(entry["boxes"], dtype=float).reshape(-1, 4)
            faces += len(entry[setting])
            pred = preds[key]
            if len(boxes) == 0 or len(pred) == 0:
                continue
            counted = np.zeros(len(boxes))
            counted[entry[setting]] = 1
            pred_recall, proposal = image_eval(pred, boxes, counted)
            curve += image_pr(pred[:, 4], proposal, pred_recall)
        # As in the MATLAB code: precision = recalled faces / proposals (0 where nothing is proposed)
        precision = curve[:, 1] / np.where(curve[:, 0] > 0, curve[:, 0], np.inf)
        recall = curve[:, 1] / max(faces, 1)
        result[setting] = voc_ap(recall, precision)
    return result
