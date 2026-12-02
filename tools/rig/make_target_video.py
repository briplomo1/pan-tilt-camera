"""Target video for the closed-loop rig: one face moving over a monitor along scripted paths.

    python tools/rig/make_target_video.py                         # data/rig/target.mp4 + target.csv
    python tools/rig/make_target_video.py --face me.jpg --screen-width-cm 53 --distance-cm 50

Play the MP4 full screen on a monitor facing the gimbal (camera at --distance-cm from the screen, centred on it).
Speeds are set in degrees per second as seen from the camera, so the same file is comparable across rows only if the
monitor size and distance are the same; the CSV records both.

Segments, in order (each joined by a 1.5 s eased move):
  sync          0.5 s white flash, then grey: line the recording up with frame 0
  hold          4 s at the centre: the tracker locks on
  sine-x-*      horizontal sine, peak speed 10 / 20 / 40 deg/s, 2 cycles each
  sine-y-*      vertical sine, peak speed 10 / 20 deg/s, 2 cycles each
  figure-8      Lissajous across the screen, peak speed ~20 deg/s, 2 cycles
  steps         jumps to +15 deg, -15 deg, back to centre, and +8 / -8 deg vertically, 2.5 s each
  occlusion     moving at 10 deg/s, hidden for 2 s, reappears further along
  wander        30 s smooth random path over the whole screen (seeded), peak speed capped at 25 deg/s
  end           3 s hold, final white flash

Outputs: <out>.mp4 and <out>.csv with one row per frame: frame, t_s, segment, x_px, y_px, face_h_px, visible,
angle_x_deg, angle_y_deg (target direction from the camera; +x right, +y down). A small frame counter and a black /
white sync square that toggles every frame sit in the bottom corners.

Default face: a frontal face from the WIDER FACE validation set (research use), one that both the stock baseline and
ESPDet-Pico detect on the board; pass --face (and optionally --box x0,y0,x1,y1) to use your own photo.

Backgrounds: real scenes, not a flat colour, so a model can't succeed only because the face is the one object on the
screen. Eight COCO train2017 photos from our neg-train split (no person annotation, no face found by YuNet, so the
background itself contains no faces): six indoor rooms and two outdoor streets / parks, with varied light and
clutter. The scene changes at the start of each segment (0.5 s cross-fade) and every 10 s during the wander, and stays
visible while the face is hidden, so false detections on the background are tested too. They are downloaded once
from images.cocodataset.org into data/rig/backgrounds/. --plain gives the old grey background.
"""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_FACE = ROOT / "data/bench/a_test/wider/val/52--Photographers/52_Photographers_photographertakingphoto_52_815.jpg"
DEFAULT_BOX = (235, 292, 722, 936)
GREY = (114, 114, 114)
# COCO train2017 files from our neg-train split (checked: no person, no YuNet face), in the order they are used
BACKGROUNDS = [
    ("000000261679.jpg", "kitchen"), ("000000317480.jpg", "living room, chair and plant"),
    ("000000308459.jpg", "street with trees"), ("000000489986.jpg", "bedroom"),
    ("000000139181.jpg", "museum interior"), ("000000453526.jpg", "bathroom"),
    ("000000543215.jpg", "park path"), ("000000484627.jpg", "dim room, greyscale"),
]
COCO_URL = "http://images.cocodataset.org/train2017/{}"


def load_backgrounds(w, h, cache: Path) -> list:
    """Each scene scaled to cover the screen (centre crop)."""
    import urllib.request
    cache.mkdir(parents=True, exist_ok=True)
    scenes = []
    for name, _ in BACKGROUNDS:
        path = cache / name
        if not path.exists():
            urllib.request.urlretrieve(COCO_URL.format(name), path)
        img = cv2.imread(str(path))
        if img is None:
            raise SystemExit(f"cannot read background {path}")
        s = max(w / img.shape[1], h / img.shape[0])
        img = cv2.resize(img, (int(np.ceil(img.shape[1] * s)), int(np.ceil(img.shape[0] * s))), interpolation=cv2.INTER_CUBIC)
        y0, x0 = (img.shape[0] - h) // 2, (img.shape[1] - w) // 2
        scenes.append(img[y0:y0 + h, x0:x0 + w].copy())
    return scenes


def scene_schedule(frames, fps) -> list:
    """Scene index per frame: next scene at each new segment (holds and transitions keep the current one), and every
    10 s inside the wander."""
    out, scene, prev, since = [], 0, None, 0
    for seg, *_ in frames:
        if seg != prev and seg not in ("hold", "transition", "sync") and prev is not None:
            scene, since = scene + 1, 0
        elif seg == "wander" and since >= 10 * fps:
            scene, since = scene + 1, 0
        out.append(scene % len(BACKGROUNDS))
        prev, since = seg if seg not in ("hold", "transition") else prev, since + 1
    return out


class Geometry:
    """Pixels on the screen <-> pan / tilt angles seen from the gimbal.

    The camera is at horizontal distance D from the screen, on the vertical line through its centre, and
    `below` cm lower than the screen's centre (0 = level with it). Angles are relative to the rest direction,
    the one that points at the screen centre (tilted up by atan(below / D)). Pan turns about a vertical axis,
    so ax = atan(X / D); tilt is the elevation change, ay = rest elevation - atan((below + Y_up) / sqrt(D^2 + X^2))
    (+y down, as on the screen).
    """

    def __init__(self, w_px, h_px, screen_w_cm, distance_cm, below_cm=0.0):
        self.w, self.h, self.d, self.below = w_px, h_px, distance_cm, below_cm
        self.cm_per_px = screen_w_cm / w_px
        self.rest = math.atan2(below_cm, distance_cm)          # elevation of the screen centre

    def to_px(self, ax, ay):
        x_cm = math.tan(math.radians(ax)) * self.d
        elevation = self.rest - math.radians(ay)
        y_up = math.tan(elevation) * math.hypot(self.d, x_cm) - self.below
        return self.w / 2 + x_cm / self.cm_per_px, self.h / 2 - y_up / self.cm_per_px

    def to_deg(self, x, y):
        x_cm = (x - self.w / 2) * self.cm_per_px
        y_up = (self.h / 2 - y) * self.cm_per_px
        elevation = math.atan2(self.below + y_up, math.hypot(self.d, x_cm))
        return math.degrees(math.atan2(x_cm, self.d)), math.degrees(self.rest - elevation)

    def half_angles(self):
        """Half extents (pan, tilt) that stay on the screen in every direction: the smaller of each pair."""
        right, top = self.to_deg(self.w, 0)
        _, bottom = self.to_deg(self.w / 2, self.h)
        _, top_c = self.to_deg(self.w / 2, 0)
        return right, min(abs(top), abs(bottom), abs(top_c))


def face_sprite(path, box, face_h, margin=0.45):
    """The face with a margin, scaled so the face box is face_h px tall, with a feathered oval alpha."""
    img = cv2.imread(str(path))
    if img is None:
        raise SystemExit(f"cannot read {path}")
    if box is None:
        box = (0, 0, img.shape[1], img.shape[0])
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    cx0, cy0 = max(0, int(x0 - margin * w)), max(0, int(y0 - margin * h))
    cx1, cy1 = min(img.shape[1], int(x1 + margin * w)), min(img.shape[0], int(y1 + margin * h))
    crop = img[cy0:cy1, cx0:cx1]
    s = face_h / h
    crop = cv2.resize(crop, (max(1, int(crop.shape[1] * s)), max(1, int(crop.shape[0] * s))), interpolation=cv2.INTER_AREA)
    hh, ww = crop.shape[:2]
    mask = np.zeros((hh, ww), np.float32)
    cv2.ellipse(mask, (ww // 2, hh // 2), (int(ww * 0.46), int(hh * 0.47)), 0, 0, 360, 1.0, -1)
    mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=max(2, ww * 0.04))
    # where the face box sits inside the sprite, relative to the sprite centre
    off = ((x0 + x1) / 2 - cx0) * s - ww / 2, ((y0 + y1) / 2 - cy0) * s - hh / 2
    return crop.astype(np.float32), mask[..., None], off


def paste(frame, sprite, mask, cx, cy):
    hh, ww = sprite.shape[:2]
    x0, y0 = int(round(cx - ww / 2)), int(round(cy - hh / 2))
    fx0, fy0, fx1, fy1 = max(0, x0), max(0, y0), min(frame.shape[1], x0 + ww), min(frame.shape[0], y0 + hh)
    if fx1 <= fx0 or fy1 <= fy0:
        return
    sx0, sy0 = fx0 - x0, fy0 - y0
    region = frame[fy0:fy1, fx0:fx1].astype(np.float32)
    m = mask[sy0:sy0 + fy1 - fy0, sx0:sx0 + fx1 - fx0]
    s = sprite[sy0:sy0 + fy1 - fy0, sx0:sx0 + fx1 - fx0]
    frame[fy0:fy1, fx0:fx1] = (region * (1 - m) + s * m).astype(np.uint8)


def build_path(fps, geo, face_half_deg, seed, lead_hold=0.0):
    """[(segment, ax_deg, ay_deg, visible, flash)] for every frame."""
    hx, hy = geo.half_angles()
    ax_max, ay_max = hx - face_half_deg[0] - 1.0, hy - face_half_deg[1] - 1.0
    A, Ay = 0.85 * ax_max, 0.75 * ay_max
    frames, pos = [], [0.0, 0.0]

    def hold(name, secs, visible=True, flash=False):
        for _ in range(int(secs * fps)):
            frames.append((name, pos[0], pos[1], visible, flash))

    def move_to(x, y, secs=1.5, name="transition"):
        x0, y0, n = pos[0], pos[1], int(secs * fps)
        for i in range(1, n + 1):
            e = 0.5 - 0.5 * math.cos(math.pi * i / n)
            frames.append((name, x0 + (x - x0) * e, y0 + (y - y0) * e, True, False))
        pos[:] = [x, y]

    def sine(name, axis, amp, peak, cycles=2):
        period = 2 * math.pi * amp / peak
        n = int(cycles * period * fps)
        for i in range(n):
            v = amp * math.sin(2 * math.pi * i / fps / period)
            frames.append((name, v if axis == "x" else 0.0, v if axis == "y" else 0.0, True, False))
        pos[:] = [0.0, 0.0]

    if lead_hold > 0:
        # Pause-and-lock layout: a centred face to pause on (the model locks on it), then a short flash to sync
        # on (shorter than the tracker's 3 s loss timeout), then the hold
        hold("lock", lead_hold)
        hold("sync", 0.3, visible=False, flash=True)
        hold("hold", 2)
    else:
        hold("sync", 0.5, visible=False, flash=True)
        hold("sync", 1.5, visible=False)
        hold("hold", 4)
    for label, v in (("slow", 10), ("mid", 20), ("fast", 40)):
        sine(f"sine-x-{label}", "x", A, v)
        hold("hold", 1)
    for label, v in (("slow", 10), ("mid", 20)):
        sine(f"sine-y-{label}", "y", Ay, v)
        hold("hold", 1)
    period = 2 * math.pi * A / 20
    for i in range(int(2 * period * fps)):
        t = i / fps
        frames.append(("figure-8", A * math.sin(2 * math.pi * t / period), Ay * math.sin(4 * math.pi * t / period), True, False))
    pos[:] = [0.0, 0.0]
    hold("hold", 1)
    for x, y in ((15, 0), (-15, 0), (0, 0), (0, min(8, Ay)), (0, -min(8, Ay)), (0, 0)):
        pos[:] = [max(-ax_max, min(ax_max, x)), y]
        hold("steps", 2.5)
    move_to(-A, 0)
    x = -A
    for i in range(int(2 * A / 10 * fps)):        # 10 deg/s across, hidden for 2 s in the middle
        x = -A + 10 * i / fps
        mid = abs(x) < 10                         # 20 deg wide band = 2 s at 10 deg/s
        frames.append(("occlusion", x, 0.0, not mid, False))
    pos[:] = [x, 0.0]
    hold("hold", 1)
    rng = np.random.default_rng(seed)
    comps = [(rng.uniform(0.03, 0.12), rng.uniform(0, 2 * math.pi), rng.uniform(0.03, 0.12), rng.uniform(0, 2 * math.pi))
             for _ in range(3)]
    raw = []
    for i in range(int(30 * fps)):
        t = i / fps
        raw.append((sum(math.sin(2 * math.pi * f * t + p) for f, p, _, _ in comps) / 3,
                    sum(math.sin(2 * math.pi * g * t + q) for _, _, g, q in comps) / 3))
    raw = np.array(raw)
    raw = raw / np.abs(raw).max(axis=0)
    path = raw * [ax_max * 0.95, ay_max * 0.9]
    speed = np.hypot(*np.diff(path, axis=0).T).max() * fps
    if speed > 25:                                # slow the whole wander down to a 25 deg/s peak
        idx = np.linspace(0, len(path) - 1, int(len(path) * speed / 25))
        path = np.stack([np.interp(idx, np.arange(len(path)), path[:, k]) for k in (0, 1)], 1)
    move_to(*path[0])
    for px, py in path:
        frames.append(("wander", float(px), float(py), True, False))
    pos[:] = [float(path[-1][0]), float(path[-1][1])]
    move_to(0, 0)
    hold("end", 3)
    hold("end", 0.5, visible=False, flash=True)
    return frames


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--face", type=Path, default=DEFAULT_FACE)
    ap.add_argument("--box", help="face box in the photo, x0,y0,x1,y1 (default: the whole photo, or the built-in box)")
    ap.add_argument("--out", type=Path, default=ROOT / "data/rig/target")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--size", default="1920x1080")
    ap.add_argument("--screen-width-cm", type=float, default=60.0, help="visible width of the monitor's picture")
    ap.add_argument("--distance-cm", type=float, default=60.0, help="camera to screen, horizontally")
    ap.add_argument("--camera-below-cm", type=float, default=0.0,
                    help="how far the camera sits below the screen's centre (it looks up at the centre at rest)")
    ap.add_argument("--face-height", type=float, default=0.30, help="face box height as a share of the screen height")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--plain", action="store_true", help="flat grey background instead of the scenes")
    ap.add_argument("--lead-hold", type=float, default=0.0,
                    help="start with this many seconds of a centred face to pause on and lock, then a 0.3 s sync flash "
                         "(for trials started from a paused, locked face)")
    args = ap.parse_args()

    w, h = map(int, args.size.lower().split("x"))
    geo = Geometry(w, h, args.screen_width_cm, args.distance_cm, args.camera_below_cm)
    box = tuple(map(int, args.box.split(","))) if args.box else (DEFAULT_BOX if args.face == DEFAULT_FACE else None)
    face_h = int(args.face_height * h)
    sprite, mask, off = face_sprite(args.face, box, face_h)
    half_deg = tuple(abs(a) for a in geo.to_deg(w / 2 + sprite.shape[1] / 2, h / 2 + sprite.shape[0] / 2))
    frames = build_path(args.fps, geo, half_deg, args.seed, args.lead_hold)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    video = cv2.VideoWriter(str(args.out.with_suffix(".mp4")), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (w, h))
    grey = np.full((h, w, 3), GREY, np.uint8)
    scenes = [grey] if args.plain else load_backgrounds(w, h, ROOT / "data/rig/backgrounds")
    schedule = [0] * len(frames) if args.plain else scene_schedule(frames, args.fps)
    fade = int(0.5 * args.fps)
    with open(args.out.with_suffix(".csv"), "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["frame", "t_s", "segment", "x_px", "y_px", "face_h_px", "visible", "angle_x_deg", "angle_y_deg",
                      "background", "screen_width_cm", "distance_cm", "camera_below_cm", "flash"])
        last_change, cur = 0, schedule[0]
        for i, (seg, ax, ay, visible, flash) in enumerate(frames):
            if schedule[i] != cur:
                prev_scene, cur, last_change = cur, schedule[i], i
            k = i - last_change
            if last_change and k < fade:     # cross-fade from the previous scene
                a = (k + 1) / fade
                base = cv2.addWeighted(scenes[cur], a, scenes[prev_scene], 1 - a, 0)
            else:
                base = scenes[cur]
            frame = np.full((h, w, 3), 255, np.uint8) if flash else base.copy()
            x, y = geo.to_px(ax, ay)
            if visible and not flash:
                paste(frame, sprite, mask, x - off[0], y - off[1])
            if not flash:
                cv2.rectangle(frame, (8, h - 40), (330, h - 8), (255, 255, 255), -1)
                cv2.putText(frame, f"{i:05d} {seg}", (16, h - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (40, 40, 40), 1, cv2.LINE_AA)
                cv2.rectangle(frame, (w - 44, h - 44), (w - 12, h - 12), (255, 255, 255) if i % 2 else (0, 0, 0), -1)
            video.write(frame)
            out.writerow([i, f"{i / args.fps:.4f}", seg, f"{x:.1f}", f"{y:.1f}", face_h, int(visible and not flash),
                          f"{ax:.3f}", f"{ay:.3f}", "grey" if args.plain else BACKGROUNDS[cur][0],
                          args.screen_width_cm, args.distance_cm, args.camera_below_cm, int(flash)])
    video.release()
    segs = {}
    for seg, *_ in frames:
        segs[seg] = segs.get(seg, 0) + 1
    print(f"{args.out.with_suffix('.mp4')}: {len(frames)} frames, {len(frames) / args.fps:.1f} s at {args.fps} fps; "
          f"screen ±{geo.half_angles()[0]:.1f} x ±{geo.half_angles()[1]:.1f} deg; face {face_h} px tall")
    print("  " + ", ".join(f"{k} {v / args.fps:.1f} s" for k, v in segs.items()))


if __name__ == "__main__":
    main()
