"""float_train's training path end to end on a synthetic dataset (CPU, randomly initialised nets):
fit() with EMA, per-epoch evaluation, checkpointing and resume; the anchor refit. Needs torch.

    python -m unittest tools.tests.test_float_train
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

    from tools.train import data, float_train, recipe, trainer
    from tools.train.models import spec
except ImportError:
    torch = None


def fake_dataset(root: Path, n: int = 6) -> None:
    rng = np.random.default_rng(0)
    (root / "images" / "w").mkdir(parents=True)
    (root / "splits").mkdir()
    split = {}
    for i in range(n):
        img = rng.integers(0, 80, (360, 480, 3), dtype=np.uint8)
        x0, y0 = 60 + 30 * i, 80
        img[y0:y0 + 120, x0:x0 + 90] = 230
        Image.fromarray(img).save(root / "images" / "w" / f"{i}.jpg")
        split[f"w/{i}.jpg"] = [[x0, y0, x0 + 90, y0 + 120]]
    for name in ("a_train", "a_val", "a_val_op", "a_test"):
        (root / "splits" / f"{name}.json").write_text(json.dumps(split))
    for name in ("neg_train", "neg_val"):
        (root / "splits" / f"{name}.json").write_text("{}")


@unittest.skipIf(torch is None, "needs torch")
class FloatTrainTest(unittest.TestCase):
    def run_fit(self, model_name: str, row: str):
        r = recipe.load(row)
        cfg = dict(r["float"], batch=2, warmup_epochs=0)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_dataset(root)
            wh = tuple(r["input_wh"])
            train = data.Faces(root, ["a_train", "neg_train"], wh, augment=True)
            val = data.Faces(root, ["a_val", "neg_val"], wh, augment=False)
            valop = data.Faces(root, ["a_val_op"], wh, augment=False)
            s = spec(model_name)
            net = (__import__("tools.train.models.scrfd", fromlist=["SCRFD"]).SCRFD() if model_name == "scrfd"
                   else __import__("tools.train.models.yolov5face", fromlist=["YOLOv5Face"]).YOLOv5Face("relu"))
            model = s.wrap(net)
            ckpt = root / "last.pt"
            log = trainer.CsvLog(root / "train.csv")
            best = float_train.fit(model, s, r, cfg, 0.01, 2, train, val, valop, "cpu", 0, log, ckpt, patience=5)
            self.assertIsNotNone(best["state"])
            self.assertGreaterEqual(best["ap50"], 0.0)
            self.assertEqual(len((root / "train.csv").read_text().strip().splitlines()), 3)   # header + 2 epochs
            # Resume: the checkpoint says epoch 1 is done, so a 2-epoch fit has nothing left to do
            resumed = float_train.fit(s.wrap(net), s, r, cfg, 0.01, 2, train, val, valop, "cpu", 0, None, ckpt)
            self.assertEqual(resumed["epoch"], best["epoch"])

    def test_fit_scrfd(self):
        self.run_fit("scrfd", "S-F")

    def test_fit_yolo(self):
        self.run_fit("yolov5n", "Y-F")

    def test_kmeans_anchors_sorted_by_area(self):
        rng = np.random.default_rng(0)
        wh = np.abs(rng.normal(30, 15, (500, 2))).astype(np.float32) + 6
        a = float_train.kmeans_anchors(wh)
        self.assertEqual(a.shape, (3, 3, 2))
        areas = a.reshape(-1, 2).prod(1)
        self.assertTrue(np.all(np.diff(areas) >= 0))


if __name__ == "__main__":
    unittest.main()
