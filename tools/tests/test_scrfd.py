"""The SCRFD port (tools/train/models/scrfd.py) against InsightFace's own ONNX export of the same
weights (buffalo_sc det_500m.onnx). Needs torch and onnxruntime, and the two files in
build/weights/scrfd_500m_bnkps/; skipped otherwise.

    python -m unittest tools.tests.test_scrfd
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

ROOT = Path(__file__).resolve().parents[2]
WEIGHTS = ROOT / "build" / "weights" / "scrfd_500m_bnkps"

try:
    import numpy as np
    import onnxruntime as ort
    import torch

    from tools.train.models import scrfd
except ImportError:   # the laptop's main venv has no torch
    torch = None


@unittest.skipIf(torch is None or not (WEIGHTS / "model.pth").exists() or not (WEIGHTS / "det_500m.onnx").exists(),
                 "needs torch, onnxruntime and build/weights/scrfd_500m_bnkps/{model.pth,det_500m.onnx}")
class ScrfdPortTest(unittest.TestCase):
    def test_matches_insightface_onnx(self):
        model = scrfd.load_checkpoint(scrfd.SCRFD(), WEIGHTS / "model.pth").eval()
        options = ort.SessionOptions()
        options.log_severity_level = 3   # the export declares 640x640 output shapes
        session = ort.InferenceSession(str(WEIGHTS / "det_500m.onnx"), options, providers=["CPUExecutionProvider"])
        h, w = 160, 224   # not square, so a transposed layout would show
        g = torch.Generator().manual_seed(0)
        rgb = torch.rand(1, 3, h, w, generator=g) * 255
        x = scrfd.normalise(rgb)
        with torch.no_grad():
            ours = model(x)
        theirs = session.run(None, {"input.1": x.numpy()})
        # InsightFace's export: scores (K, 1) per stride, then boxes (K, 4), then landmarks
        scores, dists = scrfd.flatten(ours)
        for i, stride in enumerate(scrfd.STRIDES):
            np.testing.assert_allclose(scores[i][0].numpy(), theirs[i][:, 0], atol=1e-4, err_msg=f"scores s{stride}")
            np.testing.assert_allclose(dists[i][0].numpy(), theirs[3 + i], atol=1e-3, err_msg=f"boxes s{stride}")

    def test_decode_layout(self):
        # One distance of 1 stride on every side: the box is the cell corner +- stride
        h, w = 64, 96
        outputs = [torch.zeros(1, 2, h // s, w // s) for s in scrfd.STRIDES]
        outputs += [torch.ones(1, 8, h // s, w // s) for s in scrfd.STRIDES]
        boxes, _ = scrfd.decode(tuple(outputs), (h, w))[0]
        # Stride 8, cell (y=1, x=2), anchor 1 -> index (1 * 12 + 2) * 2 + 1
        np.testing.assert_allclose(boxes[(1 * 12 + 2) * 2 + 1].numpy(), [16 - 8, 8 - 8, 16 + 8, 8 + 8])


if __name__ == "__main__":
    unittest.main()
