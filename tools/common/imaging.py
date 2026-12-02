"""Image conversions shared by the host tools.

Every dataset image is letterboxed to the camera's 320x240 and sent as big-endian RGB565,
exactly what the OV2640 delivers, so each model sees the same pixels it would see live.
"""
from __future__ import annotations

import io
from dataclasses import dataclass

import numpy as np
from PIL import Image

FRAME_WIDTH = 320
FRAME_HEIGHT = 240


@dataclass
class Letterbox:
    """How an image was fitted into the frame, to map boxes back to the original."""
    scale: float
    pad_x: int
    pad_y: int
    width: int      # original size
    height: int
    scale_y: float | None = None    # when the two axes are scaled differently (the model letterbox)

    @property
    def sy(self) -> float:
        return self.scale if self.scale_y is None else self.scale_y

    def to_frame(self, box: list[float]) -> list[float]:
        x0, y0, x1, y1 = box
        return [x0 * self.scale + self.pad_x, y0 * self.sy + self.pad_y,
                x1 * self.scale + self.pad_x, y1 * self.sy + self.pad_y]

    def to_original(self, box: list[float]) -> list[float]:
        x0, y0, x1, y1 = box
        return [(x0 - self.pad_x) / self.scale, (y0 - self.pad_y) / self.sy,
                (x1 - self.pad_x) / self.scale, (y1 - self.pad_y) / self.sy]

    def as_dict(self) -> dict:
        d = {"scale": self.scale, "pad_x": self.pad_x, "pad_y": self.pad_y, "width": self.width, "height": self.height}
        if self.scale_y is not None:
            d["scale_y"] = self.scale_y
        return d


def letterbox(image: Image.Image, width: int = FRAME_WIDTH, height: int = FRAME_HEIGHT) -> tuple[np.ndarray, Letterbox]:
    """Fit the image inside width x height keeping its aspect ratio, padding with black."""
    image = image.convert("RGB")
    scale = min(width / image.width, height / image.height)
    new_w = max(1, round(image.width * scale))
    new_h = max(1, round(image.height * scale))
    resized = image.resize((new_w, new_h), Image.BILINEAR)
    canvas = Image.new("RGB", (width, height))
    pad_x = (width - new_w) // 2
    pad_y = (height - new_h) // 2
    canvas.paste(resized, (pad_x, pad_y))
    return np.asarray(canvas, dtype=np.uint8), Letterbox(scale, pad_x, pad_y, image.width, image.height)


def rgb888_to_rgb565be(rgb: np.ndarray) -> bytes:
    """H x W x 3 uint8 -> big-endian RGB565 bytes (the camera's byte order)."""
    r = rgb[..., 0].astype(np.uint16)
    g = rgb[..., 1].astype(np.uint16)
    b = rgb[..., 2].astype(np.uint16)
    value = ((r & 0xF8) << 8) | ((g & 0xFC) << 3) | (b >> 3)
    return value.astype(">u2").tobytes()


def rgb565be_to_rgb888(data: bytes, width: int, height: int) -> np.ndarray:
    value = np.frombuffer(data, dtype=">u2", count=width * height).reshape(height, width).astype(np.uint16)
    r = ((value >> 11) & 0x1F) << 3
    g = ((value >> 5) & 0x3F) << 2
    b = (value & 0x1F) << 3
    # Repeat the top bits into the low bits so white stays 255
    rgb = np.stack([r | (r >> 5), g | (g >> 6), b | (b >> 5)], axis=-1)
    return rgb.astype(np.uint8)


# The model letterbox's padding value: ESP-DL's (and Ultralytics') grey
PAD_VALUE = 114


def rgb565_round_trip(rgb: np.ndarray) -> np.ndarray:
    """What the device's input sees of an RGB888 image after the camera's RGB565: 5-6-5 bits, expanded
    the way ESP-DL's ImagePreprocessor expands them (low bits zero, dl_image_color_common.hpp). The
    TFLite Micro backend does the same, so every row sees identical pixels."""
    return np.stack([rgb[..., 0] & 0xF8, rgb[..., 1] & 0xFC, rgb[..., 2] & 0xF8], axis=-1).astype(np.uint8)


def model_letterbox(frame: np.ndarray, width: int, height: int) -> tuple[np.ndarray, Letterbox]:
    """Fit a frame into the model's input (docs/EXPERIMENT_PLAN.md §0.3.3 step 4) exactly as ESP-DL's
    ImagePreprocessor with letterbox does (dl_image_preprocessor.cpp, dl_image_process.cpp): the
    inner size is (int)(scale * side) on the padded axis, the border is split pad / 2 before; nearest
    neighbour with source index (int)(i * src / inner) in float32; padding PAD_VALUE. Every row's
    device code uses this algorithm (ESP-DL for B0 / P, the TFLite Micro backend for S / Y)."""
    fh, fw = frame.shape[:2]
    scale_x, scale_y = np.float32(width) / np.float32(fw), np.float32(height) / np.float32(fh)
    scale = min(scale_x, scale_y)
    top = bottom = left = right = 0
    if scale_x < scale_y:
        pad = height - int(scale * np.float32(fh))
        top, bottom = pad // 2, pad - pad // 2
    else:
        pad = width - int(scale * np.float32(fw))
        left, right = pad // 2, pad - pad // 2
    inner_w, inner_h = width - left - right, height - top - bottom
    out = np.full((height, width, 3), PAD_VALUE, dtype=np.uint8)
    if (inner_w, inner_h) == (fw, fh):
        out[top:top + fh, left:left + fw] = frame
        inv_x = inv_y = np.float32(1.0)
    else:
        inv_x, inv_y = np.float32(fw) / np.float32(inner_w), np.float32(fh) / np.float32(inner_h)
        xs = np.minimum((np.arange(inner_w, dtype=np.float32) * inv_x).astype(np.int64), fw - 1)
        ys = np.minimum((np.arange(inner_h, dtype=np.float32) * inv_y).astype(np.int64), fh - 1)
        out[top:top + inner_h, left:left + inner_w] = frame[ys][:, xs]
    # Boxes map back the way ESP-DL's post-processors do: (x - border) * inv_scale, per axis
    return out, Letterbox(float(1 / inv_x), left, top, fw, fh, scale_y=float(1 / inv_y))


def device_pipeline(image: Image.Image, width: int, height: int) -> tuple[np.ndarray, Letterbox, Letterbox]:
    """§0.3.3 steps 2-4 for one image: letterbox to the 320x240 frame, RGB565 round trip, letterbox to
    the model input. Returns the input (H x W x 3 uint8 RGB) and both letterboxes (original -> frame,
    frame -> input). Training adds its augmentations around these steps (tools/train/data.py)."""
    frame, to_frame = letterbox(image)
    model_input, to_input = model_letterbox(rgb565_round_trip(frame), width, height)
    return model_input, to_frame, to_input


def decode(data: bytes, fmt: int, width: int, height: int) -> np.ndarray:
    """Any device image format -> H x W x 3 RGB uint8."""
    from tools.link.protocol import ImageFormat  # local import keeps this module dependency-light

    fmt = ImageFormat(fmt)
    if fmt == ImageFormat.JPEG:
        return np.asarray(Image.open(io.BytesIO(data)).convert("RGB"), dtype=np.uint8)
    if fmt == ImageFormat.RGB565BE:
        return rgb565be_to_rgb888(data, width, height)
    if fmt == ImageFormat.RGB888:
        return np.frombuffer(data, dtype=np.uint8, count=width * height * 3).reshape(height, width, 3).copy()
    if fmt == ImageFormat.GRAY8:
        gray = np.frombuffer(data, dtype=np.uint8, count=width * height).reshape(height, width)
        return np.repeat(gray[..., None], 3, axis=-1)
    raise ValueError(f"Unknown image format {fmt}")
