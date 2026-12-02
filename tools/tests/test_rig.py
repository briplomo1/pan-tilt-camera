"""tools/rig/analyze_rig.py on a synthetic recording: a tracker that follows the target video's truth with a fixed lag,
with the opening white flash in its camera recording."""
import csv
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None

from tools.rig import analyze_rig as rig

FPS = 30


def write_truth(path: Path) -> None:
    rows = []
    def add(seg, ax, ay, vis):
        rows.append((seg, ax, ay, vis))
    for _ in range(15):
        add("sync", 0, 0, 0)
    for _ in range(45):
        add("sync", 0, 0, 0)
    for _ in range(120):
        add("hold", 0, 0, 1)
    for i in range(300):                                  # slow horizontal sine, 15 deg amplitude
        add("sine-x-slow", 15 * math.sin(2 * math.pi * i / 150), 0, 1)
    for i in range(150):
        add("sine-y-slow", 0, 8 * math.sin(2 * math.pi * i / 75), 1)
    for x in (15, -15, 0):                                # steps
        for _ in range(75):
            add("steps", x, 0, 1)
    for i in range(120):                                  # occlusion: hidden for frames 40-99
        add("occlusion", -10 + 20 * i / 120, 0, 0 if 40 <= i < 100 else 1)
    for _ in range(60):
        add("end", 0, 0, 1)
    for _ in range(15):
        add("end", 0, 0, 0)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "t_s", "segment", "angle_x_deg", "angle_y_deg", "visible"])
        for i, (seg, ax, ay, vis) in enumerate(rows):
            w.writerow([i, f"{i / FPS:.4f}", seg, f"{ax:.3f}", f"{ay:.3f}", vis])


@unittest.skipIf(cv2 is None, "needs OpenCV")
class RigAnalysis(unittest.TestCase):
    def test_synthetic_run(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            write_truth(d / "target.csv")
            truth = rig.load_truth(d / "target.csv")
            t0, lag, rate = 52.0, 0.15, 10.0              # video frame 0 at board time 52 s; tracker at 10 fps
            log, preview = [], []
            video = cv2.VideoWriter(str(d / "live-x.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), rate, (64, 48))
            t = 50.0
            while t < t0 + truth["n"] / FPS + 1:
                k = int((t - t0 - lag) * FPS)
                kk = int((t - t0) * FPS)
                ax = truth["ax"][k] if 0 <= k < truth["n"] else 0.0
                ay = truth["ay"][k] if 0 <= k < truth["n"] else 0.0
                visible = bool(truth["visible"][kk]) if 0 <= kk < truth["n"] else False
                row = {"time_us": int(t * 1e6), "state": "TRACK" if visible else "SCAN",
                       "pan": 90 - ax, "tilt": 100 + ay, "face_count": int(visible),
                       "target": {"box": [150, 110, 170, 130]} if visible else None}
                log.append(row)
                preview.append({"time_us": row["time_us"], "model": "SYN"})
                flash = 0 <= kk < 15
                video.write(np.full((48, 64, 3), 250 if flash else 80, np.uint8))
                t += 1 / rate
            video.release()
            (d / "live-x.jsonl").write_text("\n".join(json.dumps(r) for r in log))
            (d / "live-x.preview.jsonl").write_text("\n".join(json.dumps(r) for r in preview))
            r = rig.analyse(d / "live-x.jsonl", truth, None)
            self.assertIn("flash", r["sync"])
            self.assertEqual(r["label"], "SYN")
            self.assertAlmostEqual(r["rest_pan_deg"], 90, delta=0.5)
            self.assertLess(r["scale_pan"], -0.8)           # pan runs opposite to the target's x here
            self.assertGreater(r["scale_tilt"], 0.8)
            # 0.15 s lag on a 15 deg, 5 s sine: RMS error = 15 * 2 sin(pi * 0.15 / 5) / sqrt(2) ~ 2.0 deg
            self.assertAlmostEqual(r["segments"]["sine-x-slow"]["rms_error_deg"], 2.0, delta=0.6)
            self.assertLess(r["segments"]["hold"]["rms_error_deg"], 0.5)
            self.assertLessEqual(r["overall"]["false_track_s"], 1 / rate + 1e-9)   # sync is good to one recorded frame
            self.assertTrue(r["reacquire_s"] and r["reacquire_s"][0] <= 0.2)
            self.assertTrue(all(s is not None and s <= 0.5 for s in r["step_settle_s"]))
            # The synthetic tracker falls back to SCAN while the face is hidden: the run counts as lost there
            self.assertFalse(r["completed"])
            self.assertEqual(r["lost_in_segment"], "occlusion")
            self.assertGreater(r["held_fraction"], 0.5)
            # A recording that starts part-way through the video (paused, then resumed): the motion sync still finds
            # video frame 0 to within the tracker's lag
            late = [row for row in log if row["time_us"] / 1e6 > t0 + 8.0]
            t_motion = rig.xcorr_sync(late, truth)
            self.assertAlmostEqual(t_motion, t0, delta=lag + 0.15)
            summary = rig.combine([r, r])
            self.assertEqual(summary["trials"], 2)
            self.assertIn("SYN", rig.table({"SYN": summary}))


if __name__ == "__main__":
    unittest.main()
