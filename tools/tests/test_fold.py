"""Input normalisation folded into the first conv (tools/train/models/__init__.py): the folded network on
raw pixels gives the normalised network's output. Exact for YOLOv5-face (mean 0); for SCRFD exact away
from the zero-padded border, checked on the first conv + BN. Needs torch.

    python -m unittest tools.tests.test_fold
"""
from __future__ import annotations

import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

try:
    import torch

    from tools.train.models import Normalised, fold_input_normalisation, scrfd, yolov5face
except ImportError:
    torch = None


def randomise_bn(net) -> None:
    g = torch.Generator().manual_seed(1)
    for m in net.modules():
        if isinstance(m, torch.nn.BatchNorm2d):
            m.running_mean.copy_(torch.randn(m.num_features, generator=g))
            m.running_var.copy_(torch.rand(m.num_features, generator=g) + 0.5)


@unittest.skipIf(torch is None, "needs torch")
class FoldTest(unittest.TestCase):
    def test_yolo_fold_is_exact(self):
        net = yolov5face.YOLOv5Face("relu").eval()
        randomise_bn(net)
        reference = Normalised(copy.deepcopy(net), 0.0, 255.0).eval()
        folded = Normalised(fold_input_normalisation(net, 0.0, 255.0), 0.0, 1.0).eval()
        x = torch.rand(1, 3, 160, 224) * 255
        with torch.no_grad():
            for a, b in zip(reference(x), folded(x)):
                torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-4)

    def test_scrfd_fold_is_exact_inside_the_border(self):
        net = scrfd.SCRFD().eval()
        randomise_bn(net)
        stem = copy.deepcopy(net.backbone.stem[0])                     # conv, BN, ReLU of the original
        fold_input_normalisation(net, scrfd.MEAN, scrfd.STD)
        x = torch.rand(1, 3, 64, 96) * 255
        with torch.no_grad():
            a = stem(scrfd.normalise(x))
            b = net.backbone.stem[0](x)
        torch.testing.assert_close(a[..., 1:-1, 1:-1], b[..., 1:-1, 1:-1], atol=1e-4, rtol=1e-4)

    def test_identity_wrapper_adds_no_ops(self):
        net = scrfd.SCRFD().eval()
        x = torch.rand(1, 3, 64, 96)
        with torch.no_grad():
            for a, b in zip(Normalised(net, 0.0, 1.0)(x), net(x)):
                self.assertTrue(torch.equal(a, b))


if __name__ == "__main__":
    unittest.main()
