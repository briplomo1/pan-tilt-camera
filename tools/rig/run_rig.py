"""Run the closed-loop rig for every model: deploy, record each trial while the target video plays, analyse.

    python tools/rig/run_rig.py                                        # 5 models x 3 trials, then the analysis
    python tools/rig/run_rig.py --rows P-TQT S-QC --trials 2
    python tools/rig/run_rig.py --analyse-only                         # just redo the analysis

Setup (once): the TV / monitor faces the gimbal at the geometry the video was made for (see the video's CSV:
screen width, distance, camera offset), the room lighting and TV brightness stay the same for every trial.

For each model the script deploys it (tools/models/deploy.py), then for each trial:
  1. asks you to get the video ready at its very start (paused, full screen on the TV) and press Enter;
  2. opens the live view, which starts recording at once and closes by itself after the video's length + margin;
  3. you press play on the TV as soon as the live view window appears (the opening white flash syncs it).
     The trial ends when the video does, or earlier, the first time the tracker loses the face for good after
     having tracked it (no detection for 3 s, so it falls back to scanning).
Recordings go to recordings/rig/<row>/live-*.jsonl (+ .preview.jsonl, .mp4). At the end it runs
tools/rig/analyze_rig.py on everything recorded and writes results/rig/summary.md / .json.
"""
from __future__ import annotations

import argparse
import csv
import glob
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ROWS = ["B0", "P-stock", "P-TQT", "S-QC", "Y-PC"]
DEFAULT_VIDEO = ROOT / "data/rig/target_tv60in_122cm_below30"
MARGIN_S = 20.0            # time to press play after the window opens, plus the end


def video_seconds(video: Path) -> float:
    rows = list(csv.DictReader(open(video.with_suffix(".csv"), newline="")))
    return float(rows[-1]["t_s"])


def beep() -> None:
    try:
        import winsound
        for _ in range(3):
            winsound.Beep(1200, 250)
            time.sleep(0.15)
    except Exception:  # noqa: BLE001 - not Windows: the terminal bell
        print("\a\a\a", flush=True)


def run(cmd: list[str]) -> int:
    print("  $ " + " ".join(cmd), flush=True)
    return subprocess.run(cmd).returncode


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rows", nargs="+", default=DEFAULT_ROWS)
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--video", type=Path, default=DEFAULT_VIDEO, help="video path without extension (.mp4 + .csv)")
    ap.add_argument("--port")
    ap.add_argument("--out", type=Path, default=ROOT / "recordings/rig")
    ap.add_argument("--analyse-only", action="store_true")
    ap.add_argument("--no-prompt", action="store_true",
                    help="don't wait for Enter: wait --gap seconds before each trial, then beep three times and open the "
                         "live view (press play on the TV at the beeps)")
    ap.add_argument("--gap", type=float, default=30.0, help="with --no-prompt: seconds to rewind the video between trials")
    args = ap.parse_args()
    py = sys.executable
    port = ["--port", args.port] if args.port else []

    if not args.analyse_only:
        length = video_seconds(args.video)
        print(f"Video {args.video.with_suffix('.mp4')}: {length:.0f} s; each trial records {length + MARGIN_S:.0f} s")
        for row in args.rows:
            print(f"\n=== {row}: deploying")
            if run([py, str(ROOT / "tools/models/deploy.py"), str(ROOT / "models" / row), *port]) != 0:
                print(f"{row}: deploy failed, skipping")
                continue
            for trial in range(1, args.trials + 1):
                if args.no_prompt:
                    print(f"\n{row}, trial {trial}/{args.trials}: rewind the video to its start; play it at the beeps "
                          f"(in {args.gap:.0f} s)", flush=True)
                    time.sleep(args.gap)
                    beep()
                else:
                    input(f"\n{row}, trial {trial}/{args.trials}: put the video at its start (paused, full screen) and "
                          f"press Enter. Then press play on the TV as soon as the live view window appears.")
                run([py, str(ROOT / "tools/view/live_view.py"), "--expect-row", row, "--record", "--stop-on-loss",
                     "--arm-after", "20",
                     "--duration", f"{length + MARGIN_S:.0f}", "--out", str(args.out / row), *port])

    logs = sorted(glob.glob(str(args.out / "*" / "live-*.jsonl")))
    logs = [l for l in logs if not l.endswith(".preview.jsonl")]
    if not logs:
        print("No recordings to analyse")
        return
    labelled = [f"{Path(l).parent.name}={l}" for l in logs]
    print(f"\n=== Analysing {len(logs)} recordings")
    run([py, str(ROOT / "tools/rig/analyze_rig.py"), *labelled, "--truth", str(args.video.with_suffix(".csv")),
         "--out", str(ROOT / "results/rig/summary")])


if __name__ == "__main__":
    main()
