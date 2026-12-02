"""Each model's own detection loss (docs/EXPERIMENT_PLAN.md §0.3.5), re-implemented on our outputs.

    loss_fn = losses.for_model("scrfd", input_wh=(224, 160))
    total, parts = loss_fn(outputs, targets, net)   # targets: data.Target list; parts: floats for the log

SCRFD (InsightFace SCRFDHead, loss_dfl=False): ATSS assignment (top 9 anchors per level by centre
distance, IoU >= mean + std of the candidates, anchor centre inside the face), Quality Focal Loss
(beta 2) whose positive target is the IoU of the decoded box with its face, and DIoU box loss
(weight 2) weighted by the predicted score, both averaged over the positives.

YOLOv5-face (ComputeLoss): each face matched to the anchors whose w/h ratio is within 4 at every
level, in its cell and the two nearest neighbouring cells; CIoU box loss, BCE objectness with the
IoU as target (level balance 4, 1, 0.4), BCE class; gains box 0.05, obj 1.0 x (imgsz / 640)^2,
cls 0.5 x nc / 80, as in yolov5-face's hyp.scratch.

Ignore regions (faces under 6 px, data.py) take no part: never positive, and anchors / cells on
them are left out of the negative (background) term. The outputs are probabilities (the sigmoid is
part of the deployed graph), so the BCE terms clamp them; losses are computed in float32.
"""
from __future__ import annotations

import math

import torch
from torch.nn import functional as F

EPS = 1e-6


def bce(p: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    p = p.clamp(EPS, 1 - EPS)
    return -(target * torch.log(p) + (1 - target) * torch.log(1 - p))


def box_iou(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Pairwise IoU, len(a) x len(b), x0 y0 x1 y1."""
    lt = torch.max(a[:, None, :2], b[None, :, :2])
    rb = torch.min(a[:, None, 2:], b[None, :, 2:])
    inter = (rb - lt).clamp(min=0).prod(-1)
    area_a = (a[:, 2:] - a[:, :2]).clamp(min=0).prod(-1)
    area_b = (b[:, 2:] - b[:, :2]).clamp(min=0).prod(-1)
    return inter / (area_a[:, None] + area_b[None, :] - inter + EPS)


def aligned_iou(a: torch.Tensor, b: torch.Tensor, kind: str = "iou") -> torch.Tensor:
    """IoU / DIoU / CIoU of matching rows."""
    lt = torch.max(a[:, :2], b[:, :2])
    rb = torch.min(a[:, 2:], b[:, 2:])
    inter = (rb - lt).clamp(min=0).prod(-1)
    wa, ha = (a[:, 2] - a[:, 0]).clamp(min=EPS), (a[:, 3] - a[:, 1]).clamp(min=EPS)
    wb, hb = (b[:, 2] - b[:, 0]).clamp(min=EPS), (b[:, 3] - b[:, 1]).clamp(min=EPS)
    iou = inter / (wa * ha + wb * hb - inter + EPS)
    if kind == "iou":
        return iou
    enclose = torch.max(a[:, 2:], b[:, 2:]) - torch.min(a[:, :2], b[:, :2])
    c2 = (enclose ** 2).sum(-1) + EPS
    rho2 = (((a[:, :2] + a[:, 2:]) - (b[:, :2] + b[:, 2:])) ** 2).sum(-1) / 4
    if kind == "diou":
        return iou - rho2 / c2
    v = (4 / math.pi ** 2) * (torch.atan(wb / hb) - torch.atan(wa / ha)) ** 2
    with torch.no_grad():
        alpha = v / (v - iou + (1 + EPS))
    return iou - (rho2 / c2 + v * alpha)


# --- SCRFD -----------------------------------------------------------------------------------

class ScrfdLoss:
    TOPK = 9
    QFL_BETA = 2.0
    BOX_WEIGHT = 2.0

    def __init__(self, input_wh: tuple[int, int]) -> None:
        from tools.train.models import scrfd

        self.scrfd = scrfd
        w, h = input_wh
        centers, sizes, levels, strides = [], [], [], []
        for level, s in enumerate(scrfd.STRIDES):
            c = scrfd.anchor_centers(h, w, s)
            sz = torch.tensor(scrfd.ANCHOR_SIZES[s], dtype=torch.float32).repeat(len(c) // scrfd.ANCHORS_PER_CELL)
            centers.append(c)
            sizes.append(sz)
            levels.append(torch.full((len(c),), level))
            strides.append(torch.full((len(c),), float(s)))
        self.centers = torch.cat(centers)                      # A x 2, input pixels
        half = torch.cat(sizes)[:, None] / 2
        self.anchors = torch.cat([self.centers - half, self.centers + half], 1)
        self.levels = torch.cat(levels)
        self.strides = torch.cat(strides)

    def assign(self, gt: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """ATSS. Returns, per anchor, the index of its face (-1 = background) and its IoU with it."""
        a = len(self.anchors)
        if len(gt) == 0:
            return torch.full((a,), -1, dtype=torch.long), torch.zeros(a)
        iou = box_iou(self.anchors, gt)                                        # A x G
        gc = (gt[:, :2] + gt[:, 2:]) / 2
        dist = torch.cdist(self.centers, gc)                                   # A x G
        candidates = []
        for level in range(len(self.scrfd.STRIDES)):
            idx = torch.nonzero(self.levels == level).squeeze(1)
            k = min(self.TOPK * self.scrfd.ANCHORS_PER_CELL, len(idx))         # mmdet: topk over the level's anchors
            candidates.append(idx[dist[idx].topk(k, dim=0, largest=False).indices])   # k x G
        candidates = torch.cat(candidates)                                     # C x G
        cand_iou = iou.gather(0, candidates)
        threshold = cand_iou.mean(0) + cand_iou.std(0)
        is_pos = cand_iou >= threshold[None]
        cx, cy = self.centers[candidates, 0], self.centers[candidates, 1]
        inside = torch.stack([cx - gt[None, :, 0], cy - gt[None, :, 1], gt[None, :, 2] - cx, gt[None, :, 3] - cy]).min(0).values > 0.01
        is_pos &= inside
        overlaps = torch.full_like(iou, -1.0)
        g = torch.arange(len(gt)).expand_as(candidates)
        overlaps[candidates[is_pos], g[is_pos]] = iou[candidates[is_pos], g[is_pos]]
        best, assigned = overlaps.max(1)
        assigned[best < 0] = -1
        return assigned, best.clamp(min=0)

    def __call__(self, outputs: tuple[torch.Tensor, ...], targets: list, net=None) -> tuple[torch.Tensor, dict]:
        scores, dists = self.scrfd.flatten(tuple(o.float() for o in outputs))
        scores = torch.cat(scores, 1)                                          # N x A
        dists = torch.cat(dists, 1)                                            # N x A x 4, stride units
        device = scores.device
        centers, strides = self.centers.to(device), self.strides.to(device)
        cls_terms, box_terms, pos_total, box_weight_total = [], [], 0.0, 0.0
        for n, t in enumerate(targets):
            boxes, ignore = t.boxes.to(device), t.ignore.to(device)
            assigned, _ = self.assign(boxes.cpu())
            assigned = assigned.to(device)
            weight = torch.ones_like(scores[n])
            target = torch.zeros_like(scores[n])
            # Ignore regions: anchors assigned to them, or centred inside them, take no part
            if ignore.any():
                on_ignore = (assigned >= 0) & ignore[assigned.clamp(min=0)]
                ib = boxes[ignore]
                inside = ((centers[:, None, 0] > ib[None, :, 0]) & (centers[:, None, 0] < ib[None, :, 2]) &
                          (centers[:, None, 1] > ib[None, :, 1]) & (centers[:, None, 1] < ib[None, :, 3])).any(1)
                weight[on_ignore | inside] = 0
                assigned[on_ignore] = -1
            pos = torch.nonzero(assigned >= 0).squeeze(1)
            if len(pos):
                s = strides[pos][:, None]
                pred = torch.cat([centers[pos] - dists[n, pos, :2] * s, centers[pos] + dists[n, pos, 2:] * s], 1)
                gt = boxes[assigned[pos]]
                with torch.no_grad():
                    target[pos] = aligned_iou(pred, gt).clamp(min=0)
                    w = scores[n, pos].detach()
                # Box loss in stride units, as SCRFD computes it (IoU losses are scale-free anyway)
                box_terms.append(((1 - aligned_iou(pred / s, gt / s, "diou")) * w).sum())
                box_weight_total += float(w.sum())
                pos_total += len(pos)
            p = scores[n]
            qfl = bce(p, target) * (target - p).abs().pow(self.QFL_BETA)
            cls_terms.append((qfl * weight).sum())
        avg = max(pos_total, 1.0)
        loss_cls = torch.stack(cls_terms).sum() / avg
        loss_box = (torch.stack(box_terms).sum() / max(box_weight_total, EPS) * self.BOX_WEIGHT
                    if box_terms else scores.sum() * 0)
        total = loss_cls + loss_box
        return total, {"cls": loss_cls.item(), "box": loss_box.item(), "positives": pos_total / len(targets)}


# --- YOLOv5-face -----------------------------------------------------------------------------

class YoloLoss:
    ANCHOR_T = 4.0
    BALANCE = (4.0, 1.0, 0.4)
    BIAS = 0.5          # neighbouring cells within half a cell of the face centre also predict it

    def __init__(self, input_wh: tuple[int, int], nc: int = 1) -> None:
        from tools.train.models import yolov5face

        self.y = yolov5face
        w, h = input_wh
        self.input_wh = input_wh
        self.gain_box = 0.05
        self.gain_obj = 1.0 * (max(w, h) / 640) ** 2
        self.gain_cls = 0.5 * nc / 80

    def __call__(self, outputs: tuple[torch.Tensor, ...], targets: list, net) -> tuple[torch.Tensor, dict]:
        outs = self.y.flatten(tuple(o.float() for o in outputs))       # per level N x H x W x A x 6
        device = outs[0].device
        anchors = net.anchors.to(device)                                # 3 x 3 x 2, pixels
        lbox = torch.zeros((), device=device)
        lobj = torch.zeros((), device=device)
        lcls = torch.zeros((), device=device)
        positives = 0
        for level, (stride, p) in enumerate(zip(self.y.STRIDES, outs)):
            n, gh, gw, na, _ = p.shape
            tobj = torch.zeros(p.shape[:4], device=device)
            obj_weight = torch.ones(p.shape[:4], device=device)
            anchor = anchors[level] / stride                            # in cells
            b_idx, a_idx, gj_idx, gi_idx, tboxes = [], [], [], [], []
            for b, t in enumerate(targets):
                boxes, ignore = t.boxes.to(device) / stride, t.ignore.to(device)
                if len(boxes) == 0:
                    continue
                if ignore.any():
                    # Cells centred inside an ignore region: no objectness loss
                    ib = boxes[ignore]
                    ys = torch.arange(gh, device=device) + 0.5
                    xs = torch.arange(gw, device=device) + 0.5
                    for x0, y0, x1, y1 in ib.tolist():
                        rows = (ys > y0) & (ys < y1)
                        cols = (xs > x0) & (xs < x1)
                        obj_weight[b][rows[:, None] & cols[None, :]] = 0
                    boxes = boxes[~ignore]
                    if len(boxes) == 0:
                        continue
                gxy = (boxes[:, :2] + boxes[:, 2:]) / 2
                gwh = boxes[:, 2:] - boxes[:, :2]
                ratio = gwh[:, None, :] / anchor[None, :, :]                 # G x A x 2
                match = torch.max(ratio, 1 / ratio).max(2).values < self.ANCHOR_T
                g_i, a_i = torch.nonzero(match, as_tuple=True)
                if len(g_i) == 0:
                    continue
                # YOLOv5 build_targets: the face's own cell, plus the neighbour on each side whose
                # border the centre is within half a cell of
                cxy = gxy[g_i]
                inv = torch.tensor([gw, gh], device=device, dtype=cxy.dtype) - cxy
                conds = (torch.ones(len(cxy), dtype=torch.bool, device=device),
                         ((cxy[:, 0] % 1) < self.BIAS) & (cxy[:, 0] > 1),
                         ((cxy[:, 1] % 1) < self.BIAS) & (cxy[:, 1] > 1),
                         ((inv[:, 0] % 1) < self.BIAS) & (inv[:, 0] > 1),
                         ((inv[:, 1] % 1) < self.BIAS) & (inv[:, 1] > 1))
                offs = ((0.0, 0.0), (self.BIAS, 0.0), (0.0, self.BIAS), (-self.BIAS, 0.0), (0.0, -self.BIAS))
                for cond, off in zip(conds, offs):
                    sel = torch.nonzero(cond).squeeze(1)
                    if len(sel) == 0:
                        continue
                    gij = (cxy[sel] - torch.tensor(off, device=device)).long()
                    gi = gij[:, 0].clamp(0, gw - 1)
                    gj = gij[:, 1].clamp(0, gh - 1)
                    b_idx.append(torch.full_like(gi, b))
                    a_idx.append(a_i[sel])
                    gj_idx.append(gj)
                    gi_idx.append(gi)
                    # Target: centre relative to the cell's corner (-0.5..1.5), size in cells
                    tboxes.append(torch.cat([cxy[sel] - torch.stack([gi, gj], 1).to(cxy.dtype), gwh[g_i[sel]]], 1))
            if b_idx:
                b_i, a_i, gj, gi = torch.cat(b_idx), torch.cat(a_idx), torch.cat(gj_idx), torch.cat(gi_idx)
                tbox = torch.cat(tboxes)
                ps = p[b_i, gj, gi, a_i]                                        # K x 6, probabilities
                pxy = ps[:, :2] * 2 - 0.5
                pwh = (ps[:, 2:4] * 2) ** 2 * anchor[a_i]
                pred = torch.cat([pxy - pwh / 2, pxy + pwh / 2], 1)
                tgt = torch.cat([tbox[:, :2] - tbox[:, 2:] / 2, tbox[:, :2] + tbox[:, 2:] / 2], 1)
                iou = aligned_iou(pred, tgt, "ciou")
                lbox = lbox + (1 - iou).mean()
                tobj[b_i, gj, gi, a_i] = iou.detach().clamp(0).to(tobj.dtype)
                obj_weight[b_i, gj, gi, a_i] = 1
                lcls = lcls + bce(ps[:, 5], torch.ones_like(ps[:, 5])).mean()
                positives += len(b_i)
            lobj = lobj + (bce(p[..., 4], tobj) * obj_weight).sum() / obj_weight.numel() * self.BALANCE[level]
        n = outs[0].shape[0]
        total = (lbox * self.gain_box + lobj * self.gain_obj + lcls * self.gain_cls) * n
        return total, {"box": lbox.item(), "obj": lobj.item(), "cls": lcls.item(), "positives": positives / n}


def for_model(name: str, input_wh: tuple[int, int]):
    return ScrfdLoss(input_wh) if name == "scrfd" else YoloLoss(input_wh)
