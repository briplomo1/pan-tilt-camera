"""The S/Y training and evaluation data (docs/EXPERIMENT_PLAN.md §0.3.3-0.3.4): the device's image
pipeline, with the training augmentations placed where their real-world causes act.

    ds = Faces(data, ["a_train", "neg_train"], input_wh=(224, 160), augment=True)
    image, target = ds[i]       # image: 3 x H x W uint8 RGB as the model sees it (before normalisation)
                                # target: boxes N x 4 (input pixels), ignore N (bool), key, letterboxes

Per image:
  1. decode (RGB)
  -  geometric augmentation on the original image: random 4:3 zoom crop, horizontal flip
  2. letterbox to the 320x240 frame
  -  photometric augmentation on the frame: HSV jitter, Gaussian blur, motion blur, sensor noise
     (the camera's own blur and noise arise at its resolution, so they are applied there)
  3. RGB565 round trip
  4. letterbox to the model input (tools/common/imaging.py, identical to the device)

Calibration and evaluation use the same steps without the augmentations. Boxes under
MIN_BOX_PX tall at the model input become ignore regions (neither positive nor negative).
Randomness is drawn from (seed, epoch, index), so a run is reproducible whatever the worker count.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFilter

from tools.common.imaging import Letterbox, letterbox, model_letterbox, rgb565_round_trip

MIN_BOX_PX = 6.0
SEED = 2026


@dataclass(frozen=True)
class Augment:
    """§0.3.4. The values are the recipe's (infra/aws/rows/base.yaml); these are the plan's defaults."""
    crop_min: float = 0.30          # crop side as a fraction of the largest 4:3 window in the image
    crop_max: float = 1.00
    flip: float = 0.5
    hsv_h: float = 0.015
    hsv_s: float = 0.7
    hsv_v: float = 0.4
    blur_p: float = 0.3
    blur_sigma: tuple[float, float] = (0.1, 1.5)
    motion_p: float = 0.2
    motion_kernel: tuple[int, int] = (3, 9)
    noise_p: float = 0.3
    noise_sigma: tuple[float, float] = (0.0, 8.0)

    @staticmethod
    def from_recipe(d: dict) -> "Augment":
        d = dict(d)
        for k in ("blur_sigma", "motion_kernel", "noise_sigma"):
            if k in d:
                d[k] = tuple(d[k])
        return Augment(**d)


@dataclass
class Target:
    key: str
    boxes: torch.Tensor             # N x 4, model-input pixels
    ignore: torch.Tensor            # N, True = ignore region
    gt_original: list               # the split's boxes, original pixels (evaluation)
    to_frame: Letterbox             # original (after any crop/flip: identity at eval) -> frame
    to_input: Letterbox             # frame -> model input


def subset(keys: list[str], n: int) -> list[str]:
    """n keys spread evenly over the (sorted) list, for smoke runs: faces and negatives both appear."""
    step = max(1, len(keys) // n)
    return keys[::step][:n]


def load_split(data: Path, name: str) -> dict[str, list]:
    return json.loads((data / "splits" / f"{name}.json").read_text())


def zoom_crop(image: Image.Image, boxes: np.ndarray, rng: np.random.Generator, a: Augment):
    """A random 4:3 window covering crop_min-crop_max of the largest 4:3 window; faces whose centre
    falls inside are kept (clipped), the others dropped."""
    w, h = image.size
    full_h = min(h, w * 3 / 4)
    ch = full_h * rng.uniform(a.crop_min, a.crop_max)
    cw = ch * 4 / 3
    x0 = rng.uniform(0, max(0.0, w - cw))
    y0 = rng.uniform(0, max(0.0, h - ch))
    box = (int(round(x0)), int(round(y0)), int(round(x0 + cw)), int(round(y0 + ch)))
    image = image.crop(box)
    if len(boxes):
        cx, cy = (boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2
        inside = (cx >= box[0]) & (cx < box[2]) & (cy >= box[1]) & (cy < box[3])
        boxes = boxes[inside] - np.array([box[0], box[1], box[0], box[1]], dtype=np.float32)
        boxes = np.clip(boxes, 0, [box[2] - box[0], box[3] - box[1]] * 2)
    return image, boxes


def hsv_jitter(rgb: np.ndarray, rng: np.random.Generator, a: Augment) -> np.ndarray:
    """YOLOv5's augment_hsv: random gains on hue, saturation and value via lookup tables."""
    import cv2

    gains = rng.uniform(-1, 1, 3) * [a.hsv_h, a.hsv_s, a.hsv_v] + 1
    hue, sat, val = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV))
    x = np.arange(256, dtype=np.float32)
    lut_h = ((x * gains[0]) % 180).astype(np.uint8)
    lut_s = np.clip(x * gains[1], 0, 255).astype(np.uint8)
    lut_v = np.clip(x * gains[2], 0, 255).astype(np.uint8)
    hsv = cv2.merge((cv2.LUT(hue, lut_h), cv2.LUT(sat, lut_s), cv2.LUT(val, lut_v)))
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)


def motion_blur(rgb: np.ndarray, rng: np.random.Generator, a: Augment) -> np.ndarray:
    import cv2

    k = int(rng.integers(a.motion_kernel[0], a.motion_kernel[1] + 1))
    kernel = np.zeros((k, k), dtype=np.float32)
    kernel[k // 2, :] = 1.0
    rot = cv2.getRotationMatrix2D(((k - 1) / 2, (k - 1) / 2), float(rng.uniform(0, 180)), 1.0)
    kernel = cv2.warpAffine(kernel, rot, (k, k))
    kernel /= max(kernel.sum(), 1e-6)
    return cv2.filter2D(rgb, -1, kernel, borderType=cv2.BORDER_REFLECT)


def photometric(frame: np.ndarray, rng: np.random.Generator, a: Augment) -> np.ndarray:
    frame = hsv_jitter(frame, rng, a)
    if rng.random() < a.blur_p:
        sigma = float(rng.uniform(*a.blur_sigma))
        frame = np.asarray(Image.fromarray(frame).filter(ImageFilter.GaussianBlur(sigma)))
    if rng.random() < a.motion_p:
        frame = motion_blur(frame, rng, a)
    if rng.random() < a.noise_p:
        sigma = rng.uniform(*a.noise_sigma)
        frame = np.clip(frame + rng.normal(0, sigma, frame.shape), 0, 255).astype(np.uint8)
    return frame


class Faces(torch.utils.data.Dataset):
    def __init__(self, data: Path, splits: list[str], input_wh: tuple[int, int], augment: bool,
                 aug: Augment | None = None, seed: int = SEED, keys: list[str] | None = None,
                 gt: dict[str, list] | None = None) -> None:
        """splits: names under data/splits/; or gt: {image path under data/images: boxes} directly
        (full WIDER val, tools/train/evaluate.py)."""
        self.data, self.input_wh, self.augment = Path(data), tuple(input_wh), augment
        self.aug, self.seed, self.epoch = aug or Augment(), seed, 0
        self.gt: dict[str, list] = dict(gt or {})
        for name in splits:
            self.gt.update(load_split(self.data, name))
        self.keys = keys if keys is not None else sorted(self.gt)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch      # read by the workers, which are re-created every epoch

    def __len__(self) -> int:
        return len(self.keys)

    def image(self, key: str) -> Image.Image:
        with Image.open(self.data / "images" / key) as im:
            return im.convert("RGB")

    def __getitem__(self, i: int) -> tuple[torch.Tensor, Target]:
        key = self.keys[i]
        image = self.image(key)
        boxes = np.array(self.gt[key], dtype=np.float32).reshape(-1, 4)
        rng = np.random.default_rng([self.seed, self.epoch, i])
        if self.augment:
            image, boxes = zoom_crop(image, boxes, rng, self.aug)
            if rng.random() < self.aug.flip:
                image = image.transpose(Image.FLIP_LEFT_RIGHT)
                boxes = np.stack([image.width - boxes[:, 2], boxes[:, 1], image.width - boxes[:, 0], boxes[:, 3]], 1) \
                    if len(boxes) else boxes
        frame, to_frame = letterbox(image)
        if self.augment:
            frame = photometric(frame, rng, self.aug)
        model_input, to_input = model_letterbox(rgb565_round_trip(frame), *self.input_wh)
        boxes_in = np.array([to_input.to_frame(to_frame.to_frame(b)) for b in boxes], dtype=np.float32).reshape(-1, 4)
        ignore = (boxes_in[:, 3] - boxes_in[:, 1]) < MIN_BOX_PX
        target = Target(key, torch.from_numpy(boxes_in), torch.from_numpy(ignore), self.gt[key], to_frame, to_input)
        return torch.from_numpy(model_input).permute(2, 0, 1).contiguous(), target


def collate(items: list) -> tuple[torch.Tensor, list[Target]]:
    return torch.stack([x for x, _ in items]), [t for _, t in items]


def loader(ds: Faces, batch: int, shuffle: bool, workers: int, epoch: int = 0, drop_last: bool = False):
    ds.set_epoch(epoch)
    g = torch.Generator().manual_seed(SEED * 1000 + epoch)
    return torch.utils.data.DataLoader(ds, batch_size=batch, shuffle=shuffle, num_workers=workers, collate_fn=collate,
                                       generator=g, drop_last=drop_last, persistent_workers=False,
                                       pin_memory=torch.cuda.is_available())


def to_original(boxes: torch.Tensor, target: Target) -> list[list[float]]:
    """Model-input boxes -> original image pixels (evaluation; never used on augmented samples)."""
    out = []
    for b in boxes.tolist():
        out.append(target.to_frame.to_original(target.to_input.to_original(b)))
    return out


def face_heights(boxes: torch.Tensor) -> torch.Tensor:
    return boxes[:, 3] - boxes[:, 1]


def stats(ds: Faces, n: int = 200) -> dict:
    """Quick look at what the pipeline produces (faces per image, sizes at the input)."""
    heights, counts, ignored = [], [], 0
    for i in range(min(n, len(ds))):
        _, t = ds[i]
        counts.append(len(t.boxes))
        heights += face_heights(t.boxes).tolist()
        ignored += int(t.ignore.sum())
    return {"images": min(n, len(ds)), "faces_per_image": float(np.mean(counts)) if counts else 0.0,
            "median_height_px": float(np.median(heights)) if heights else math.nan, "ignored": ignored}
