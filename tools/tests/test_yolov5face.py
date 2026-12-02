"""The YOLOv5n-0.5-face port (tools/train/models/yolov5face.py) against the original module tree.

The reference forward below runs the checkpoint's own layers, wired by the checkpoint's own `f`
(from) indices, with the upstream forward code of each block (deepcam-cn/yolov5-face
models/common.py, models/yolo.py), so it shares nothing with the port but the file. Needs torch and
build/weights/yolov5n-0.5-face.pt; skipped otherwise.

    python -m unittest tools.tests.test_yolov5face
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT = ROOT / "build" / "weights" / "yolov5n-0.5-face.pt"

try:
    import torch

    from tools.train.models import yolov5face
except ImportError:
    torch = None


def reference_forward(original, x):
    """Upstream forward code, applied to the original modules."""
    def conv(m, t):
        return m.act(m.bn(m.conv(t)))

    def block(m, t):
        kind = type(m).__name__
        if kind == "Conv":
            return conv(m, t)
        if kind == "StemBlock":
            s1 = conv(m.stem_1, t)
            return conv(m.stem_3, torch.cat((conv(m.stem_2b, conv(m.stem_2a, s1)), m.stem_2p(s1)), 1))
        if kind == "ShuffleV2Block":
            if m.stride == 1:
                x1, x2 = t.chunk(2, dim=1)
                out = torch.cat((x1, m.branch2(x2)), dim=1)
            else:
                out = torch.cat((m.branch1(t), m.branch2(t)), dim=1)
            b, c, h, w = out.shape
            return out.view(b, 2, c // 2, h, w).transpose(1, 2).contiguous().view(b, -1, h, w)
        if kind == "C3":
            inner = t
            for bott in m.m:
                inner = conv(bott.cv2, conv(bott.cv1, conv(m.cv1, t) if inner is t else inner))
            return conv(m.cv3, torch.cat((inner, conv(m.cv2, t)), 1))
        if kind == "Sequential":
            for sub in m:
                t = block(sub, t)
            return t
        if kind == "Upsample":
            return m(t)
        raise TypeError(kind)

    outputs = []
    for layer in original.model:
        f = layer.f
        if type(layer).__name__ == "Detect":
            return [layer.m[i](outputs[j]) for i, j in enumerate(f)]
        inp = x if f == -1 and not outputs else (outputs[-1] if f == -1 else [outputs[-1] if k == -1 else outputs[k] for k in f])
        if type(layer).__name__ == "Concat":
            out = torch.cat(inp, layer.d)
        else:
            out = block(layer, inp)
        outputs.append(out)


@unittest.skipIf(torch is None or not CHECKPOINT.exists(), "needs torch and build/weights/yolov5n-0.5-face.pt")
class YoloV5FacePortTest(unittest.TestCase):
    def test_matches_original_modules(self):
        original = yolov5face.read_original(CHECKPOINT).eval()
        model = yolov5face.load_original(yolov5face.YOLOv5Face("silu"), yolov5face.read_checkpoint(CHECKPOINT)).eval()
        g = torch.Generator().manual_seed(0)
        x = yolov5face.normalise(torch.rand(2, 3, 160, 224, generator=g) * 255)
        with torch.no_grad():
            raw = reference_forward(original, x)        # per level N x 48 x H x W, before the sigmoid
            ours = model(x)
        rows = [a * 16 + c for a in range(3) for c in yolov5face.KEPT_CHANNELS]
        for level, (r, o) in enumerate(zip(raw, ours)):
            torch.testing.assert_close(o, torch.sigmoid(r[:, rows]), atol=1e-5, rtol=1e-4, msg=f"level {level}")

    def test_decode_matches_upstream_formula(self):
        # One cell, anchor 1 at stride 16: x = (0.5*2 - 0.5 + gx) * 16, w = (0.5*2)^2 * anchor w
        h, w = 64, 64
        outputs = [torch.full((1, 18, h // s, w // s), 0.5) for s in yolov5face.STRIDES]
        anchors = torch.tensor(yolov5face.ANCHORS, dtype=torch.float32).view(3, 3, 2)
        boxes, scores = yolov5face.decode(tuple(outputs), (h, w), anchors)[0]
        n8 = (h // 8) * (w // 8) * 3
        k = n8 + (1 * (w // 16) + 2) * 3 + 1          # stride 16, cell y=1, x=2, anchor 1
        cx, cy = (0.5 + 2) * 16, (0.5 + 1) * 16
        torch.testing.assert_close(boxes[k], torch.tensor([cx - 43 / 2, cy - 55 / 2, cx + 43 / 2, cy + 55 / 2]))
        self.assertAlmostEqual(float(scores[k]), 0.25)


if __name__ == "__main__":
    unittest.main()
