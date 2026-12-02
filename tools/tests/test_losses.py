"""The training losses (tools/train/losses.py) on the real architectures, randomly initialised:
assignment sanity, ignore regions, and that a few steps on one image reduce the loss. Needs torch.

    python -m unittest tools.tests.test_losses
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

try:
    import torch

    from tools.common.imaging import Letterbox
    from tools.train import data, losses
    from tools.train.models import Normalised, scrfd, yolov5face
except ImportError:
    torch = None

W, H = 224, 160


def target(boxes, ignore=None) -> "data.Target":
    boxes = torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4)
    ignore = torch.tensor(ignore if ignore is not None else [False] * len(boxes))
    identity = Letterbox(1.0, 0, 0, W, H)
    return data.Target("k", boxes, ignore, boxes.tolist(), identity, identity)


def image(seed: int = 0) -> "torch.Tensor":
    g = torch.Generator().manual_seed(seed)
    x = torch.rand(1, 3, H, W, generator=g) * 255
    x[:, :, 60:100, 90:130] = 220          # a bright square where the "face" is
    return x


@unittest.skipIf(torch is None, "needs torch")
class LossTest(unittest.TestCase):
    def test_atss_positives_sit_inside_the_face(self):
        loss = losses.ScrfdLoss((W, H))
        assigned, _ = loss.assign(torch.tensor([[90.0, 60, 130, 100]]))
        pos = torch.nonzero(assigned >= 0).squeeze(1)
        self.assertGreater(len(pos), 0)
        c = loss.centers[pos]
        self.assertTrue(bool(((c[:, 0] > 90) & (c[:, 0] < 130) & (c[:, 1] > 60) & (c[:, 1] < 100)).all()))

    def test_no_faces_is_all_background(self):
        assigned, _ = losses.ScrfdLoss((W, H)).assign(torch.zeros(0, 4))
        self.assertTrue(bool((assigned == -1).all()))

    def check_overfit(self, net, loss_fn, steps: int = 25):
        torch.manual_seed(0)
        model = Normalised(net, *((scrfd.MEAN, scrfd.STD) if isinstance(net, scrfd.SCRFD) else (0.0, 255.0)))
        model.train()
        opt = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
        x, t = image(), [target([[90, 60, 130, 100]])]
        first = None
        for _ in range(steps):
            total, parts = loss_fn(model(x), t, net)
            self.assertTrue(torch.isfinite(total))
            opt.zero_grad()
            total.backward()
            opt.step()
            first = first if first is not None else total.item()
        self.assertGreater(parts["positives"], 0)
        self.assertLess(float(total), first * 0.7, f"{type(net).__name__}: {first:.4f} -> {float(total):.4f}")

    def test_scrfd_loss_decreases(self):
        self.check_overfit(scrfd.SCRFD(), losses.ScrfdLoss((W, H)))

    def test_yolo_loss_decreases(self):
        self.check_overfit(yolov5face.YOLOv5Face("relu"), losses.YoloLoss((W, H)))

    def test_ignore_regions_make_no_positives(self):
        x = image()
        for net, fn in ((scrfd.SCRFD(), losses.ScrfdLoss((W, H))), (yolov5face.YOLOv5Face(), losses.YoloLoss((W, H)))):
            mean, std = (scrfd.MEAN, scrfd.STD) if isinstance(net, scrfd.SCRFD) else (0.0, 255.0)
            out = Normalised(net, mean, std)(x)
            _, parts = fn(out, [target([[90, 60, 130, 100]], [True])], net)
            self.assertEqual(parts["positives"], 0)


if __name__ == "__main__":
    unittest.main()
