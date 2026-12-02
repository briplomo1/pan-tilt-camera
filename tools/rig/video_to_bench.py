"""Bench frames from the rig video, as the gimbal's camera sees the screen at rest.

    python tools/rig/video_to_bench.py data/rig/target_tv60in_122cm_below30 --every 10
    python tools/bench/run_bench.py data/bench/rig_frames --expect-row B0 --tag rig_frames

Each sampled video frame is placed in a 320x240 camera frame at the scale the camera sees the screen from the
geometry in the video's CSV (screen width, distance, camera offset) and the camera's horizontal field of view
(54 deg, as the tracker assumes); the area around the screen is a dark room grey. Writes PNGs and gt.json (the
face box in camera pixels, or no box while the face is hidden) to data/bench/rig_frames/. This tests detection
on the rig target alone, with no gimbal motion: the per-frame detection rate each model can reach on it.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FACE_ASPECT = (722 - 235) / (936 - 292)     # width / height of the default face box (make_target_video.py)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video", type=Path, help="video path without extension (the .mp4 and .csv beside it)")
    ap.add_argument("--every", type=int, default=10)
    ap.add_argument("--hfov", type=float, default=54.0, help="camera horizontal field of view, degrees")
    ap.add_argument("--out", type=Path, default=ROOT / "data/bench/rig_frames")
    args = ap.parse_args()

    rows = list(csv.DictReader(open(args.video.with_suffix(".csv"), newline="")))
    cap = cv2.VideoCapture(str(args.video.with_suffix(".mp4")))
    w_px, h_px = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    screen_w = float(rows[0]["screen_width_cm"])
    dist = float(rows[0]["distance_cm"])
    below = float(rows[0].get("camera_below_cm") or 0)
    slant = math.hypot(dist, below)
    visible_w_cm = 2 * slant * math.tan(math.radians(args.hfov / 2))
    scale = 320 / visible_w_cm * screen_w / w_px          # camera px per screen px
    sw, sh = round(w_px * scale), round(h_px * scale)
    x0, y0 = (320 - sw) // 2, (240 - sh) // 2
    args.out.mkdir(parents=True, exist_ok=True)
    gt, kept = {}, 0
    for i in range(0, len(rows), args.every):
        r = rows[i]
        if r["segment"] == "sync" or r["segment"] == "end" and r["visible"] == "0":
            continue
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, frame = cap.read()
        if not ok:
            break
        cam = np.full((240, 320, 3), 40, np.uint8)
        small = cv2.resize(frame, (sw, sh), interpolation=cv2.INTER_AREA)
        sx0, sy0 = max(0, -x0), max(0, -y0)
        dx0, dy0 = max(0, x0), max(0, y0)
        ww, hh = min(sw - sx0, 320 - dx0), min(sh - sy0, 240 - dy0)
        cam[dy0:dy0 + hh, dx0:dx0 + ww] = small[sy0:sy0 + hh, sx0:sx0 + ww]
        name = f"f{i:05d}_{r['segment']}.png"
        cv2.imwrite(str(args.out / name), cam)
        boxes = []
        if r["visible"] == "1":
            fh = float(r["face_h_px"]) * scale
            fw = fh * FACE_ASPECT
            cx, cy = x0 + float(r["x_px"]) * scale, y0 + float(r["y_px"]) * scale
            box = [cx - fw / 2, cy - fh / 2, cx + fw / 2, cy + fh / 2]
            if box[0] >= 0 and box[1] >= 0 and box[2] <= 320 and box[3] <= 240:
                boxes = [[round(v, 1) for v in box]]
            else:
                continue                                    # face partly outside the camera view at rest: skip
        gt[name] = boxes
        kept += 1
    (args.out / "gt.json").write_text(json.dumps(gt))
    faces = sum(1 for b in gt.values() if b)
    print(f"{kept} frames ({faces} with the face, {kept - faces} hidden) in {args.out}; screen {sw}x{sh} px in the "
          f"camera frame, face about {float(rows[0]['face_h_px']) * scale:.0f} px tall")


if __name__ == "__main__":
    main()
