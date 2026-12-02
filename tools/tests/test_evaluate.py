"""The common evaluator (tools/train/evaluate.py): post-processing and the full path from model
outputs to score.py metrics, with an oracle that encodes the ground truth. Needs torch.

    python -m unittest tools.tests.test_evaluate
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

try:
    import numpy as np
    import torch
    from PIL import Image

    from tools.train import data, evaluate
    from tools.train.models import scrfd, spec
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "needs torch")
class EvaluateTest(unittest.TestCase):
    def test_postprocess_threshold_nms_cap(self):
        from tools.common.imaging import Letterbox

        identity = Letterbox(1.0, 0, 0, 320, 240)
        boxes = torch.tensor([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60], [80, 80, 90, 90]], dtype=torch.float32)
        scores = torch.tensor([0.9, 0.8, 0.04, 0.5])
        b, s = evaluate.postprocess(boxes, scores, identity)
        np.testing.assert_allclose(s, [0.9, 0.5])                    # overlap suppressed, 0.04 dropped
        many = torch.stack([torch.tensor([i * 20.0, 0, i * 20 + 10, 10]) for i in range(30)])
        b, s = evaluate.postprocess(many, torch.linspace(0.9, 0.1, 30), identity)
        self.assertEqual(len(b), evaluate.MAX_DETECTIONS)

    def test_frame_mapping_truncates_like_espdl(self):
        from tools.common.imaging import Letterbox

        lb = Letterbox(0.5, 4, 0, 320, 240, scale_y=0.5)
        out = evaluate.to_frame_pixels(np.array([[10.9, 3.7, 20.2, 9.9]]), lb)
        np.testing.assert_array_equal(out, [[13, 7, 32, 19]])          # (10.9-4)*2 = 13.8 -> 13

    def test_oracle_scores_ap_one(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "images" / "s").mkdir(parents=True)
            (root / "splits").mkdir()
            Image.fromarray(np.zeros((480, 640, 3), dtype=np.uint8)).save(root / "images" / "s" / "a.png")
            Image.fromarray(np.zeros((300, 400, 3), dtype=np.uint8)).save(root / "images" / "s" / "neg.png")
            (root / "splits" / "t.json").write_text(json.dumps({"s/a.png": [[200, 100, 360, 300]], "s/neg.png": []}))
            ds = data.Faces(root, ["t"], (224, 160), augment=False)
            truth = {t.key: t for t in (ds[i][1] for i in range(len(ds)))}

            def oracle(images):
                # One stride-8 anchor encodes the face exactly (SCRFD's distance encoding)
                h, w = 160, 224
                outs = [torch.zeros(len(images), 2, h // s, w // s) for s in scrfd.STRIDES]
                outs += [torch.zeros(len(images), 8, h // s, w // s) for s in scrfd.STRIDES]
                for n, key in enumerate(ds.keys[:len(images)]):
                    for x0, y0, x1, y1 in truth[key].boxes.tolist():
                        cx, cy = int((x0 + x1) / 2 // 8), int((y0 + y1) / 2 // 8)
                        ax, ay = cx * 8, cy * 8
                        outs[0][n, 0, cy, cx] = 0.9
                        outs[3][n, 0:4, cy, cx] = torch.tensor([ax - x0, ay - y0, x1 - ax, y1 - ay]) / 8
                return tuple(outs)

            s = spec("scrfd")
            entries = evaluate.run(oracle, s.decode, {}, ds, batch=2, workers=0)
            self.assertEqual(len(entries), 2)
            self.assertAlmostEqual(evaluate.ap50(entries), 1.0)
            face = next(e for e in entries if e.key == "s/a.png")
            np.testing.assert_allclose(face.dets[0][0], [200, 100, 360, 300], atol=3.0)   # whole frame pixels


if __name__ == "__main__":
    unittest.main()
