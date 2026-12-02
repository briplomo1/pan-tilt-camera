"""The S/Y data pipeline (tools/train/data.py) on a synthetic dataset. Needs torch; skipped otherwise.

    python -m unittest tools.tests.test_train_data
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

    from tools.train import data
except ImportError:
    torch = None


def make_dataset(root: Path) -> None:
    (root / "images" / "set").mkdir(parents=True)
    (root / "splits").mkdir()
    rng = np.random.default_rng(1)
    Image.fromarray(rng.integers(0, 256, (480, 800, 3), dtype=np.uint8)).save(root / "images" / "set" / "a.jpg")
    Image.fromarray(rng.integers(0, 256, (300, 300, 3), dtype=np.uint8)).save(root / "images" / "set" / "b.jpg")
    split = {"set/a.jpg": [[100, 120, 260, 300], [600, 50, 606, 58]], "set/b.jpg": []}
    (root / "splits" / "toy.json").write_text(json.dumps(split))


@unittest.skipIf(torch is None, "needs torch")
class TrainDataTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        make_dataset(self.root)

    def tearDown(self):
        self.tmp.cleanup()

    def test_eval_pipeline_round_trips_boxes(self):
        ds = data.Faces(self.root, ["toy"], (224, 160), augment=False)
        image, target = ds[ds.keys.index("set/a.jpg")]
        self.assertEqual(tuple(image.shape), (3, 160, 224))
        self.assertEqual(image.dtype, torch.uint8)
        back = data.to_original(target.boxes, target)
        np.testing.assert_allclose(back, target.gt_original, atol=1e-3)
        # The 6x8 px face is ~1 px tall at the input: an ignore region, the big face is not
        self.assertEqual(target.ignore.tolist(), [False, True])

    def test_negative_has_no_boxes(self):
        ds = data.Faces(self.root, ["toy"], (224, 160), augment=True)
        _, target = ds[ds.keys.index("set/b.jpg")]
        self.assertEqual(tuple(target.boxes.shape), (0, 4))

    def test_augmentation_is_reproducible_and_varies_by_epoch(self):
        ds = data.Faces(self.root, ["toy"], (224, 160), augment=True)
        i = ds.keys.index("set/a.jpg")
        a1, t1 = ds[i]
        a2, t2 = ds[i]
        self.assertTrue(torch.equal(a1, a2))
        self.assertTrue(torch.equal(t1.boxes, t2.boxes))
        ds.set_epoch(1)
        b, _ = ds[i]
        self.assertFalse(torch.equal(a1, b))

    def test_augmented_boxes_stay_inside_the_input(self):
        ds = data.Faces(self.root, ["toy"], (224, 160), augment=True)
        i = ds.keys.index("set/a.jpg")
        for epoch in range(20):
            ds.set_epoch(epoch)
            _, t = ds[i]
            if len(t.boxes):
                self.assertTrue(bool((t.boxes[:, 0] >= -1e-3).all() and (t.boxes[:, 2] <= 224 + 1e-3).all()))
                self.assertTrue(bool((t.boxes[:, 1] >= -1e-3).all() and (t.boxes[:, 3] <= 160 + 1e-3).all()))

    def test_loader_batches(self):
        ds = data.Faces(self.root, ["toy"], (224, 160), augment=True)
        images, targets = next(iter(data.loader(ds, batch=2, shuffle=True, workers=0)))
        self.assertEqual(tuple(images.shape), (2, 3, 160, 224))
        self.assertEqual(len(targets), 2)


if __name__ == "__main__":
    unittest.main()
