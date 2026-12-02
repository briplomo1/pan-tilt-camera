"""Closed-loop rig analysis: how well the gimbal followed the face in the rig target video.

    python tools/rig/analyze_rig.py recordings/live-20261202-101500.jsonl [more logs ...]
    python tools/rig/analyze_rig.py recordings/live-*.jsonl --truth data/rig/target.csv --out results/rig/summary

The run (once per model, 3 trials each, same controller):
  1. Deploy the model (tools/models/deploy.py models/<row>), put the monitor at the distance given to
     make_target_video.py, centred in front of the camera, and the gimbal at its rest position.
  2. Start the recorder: python tools/view/live_view.py --expect-row <row>, press r to record.
  3. Play data/rig/target.mp4 full screen from the start; stop recording after the final white flash.
Each recording gives live-<stamp>.jsonl (telemetry for every tracker frame: time, state, commanded pan /
tilt, the tracked box), live-<stamp>.preview.jsonl and live-<stamp>.mp4 (the camera view).

What this script does with each recording:
  * Sync: finds the video's opening white flash in the camera recording (mean brightness jump) and takes
    that frame's board time as video frame 0 (good to one recorded camera frame); the closing flash
    checks the timing (drift). Without a
    usable recording it falls back to the lag that best lines the mount's pan up with the target's
    horizontal path (cross-correlation), which absorbs the tracker's own lag (reported as such).
  * Calibration: the mount's rest direction (pan0, tilt0) is the median pan / tilt over the last 2 s of
    the opening hold, when the face sits at the screen centre; the sign and scale of pan / tilt against
    the target's angle come from a fit over the slow horizontal / vertical sines (a scale far from 1
    means the distance or screen width given to make_target_video.py is wrong).
  * Error: for every tracker frame, the angle between where the mount points and where the face is
    (target.csv, the video frame showing at that time), time-weighted (a slow model's frames each
    count for longer).

Reported per segment of the video and overall:
  rms_error_deg / median_error_deg   pointing error while the face is visible
  time_on_target                     share of visible time within 3 deg
  lock_ratio                         share of visible time in TRACK with a face
  detect_ratio                       share of visible time with any face detected
  false_track_s                      time in TRACK with a detection while the face is hidden
  reacquire_s                        occlusion: time from reappearance to the next lock
  step_settle_s                      steps: time from each jump until within 3 deg for 0.5 s
  loop_fps                           tracker frames per second
  completed / lost_at_video_s / lost_in_segment / held_fraction
                                     whether the tracker held on to the end of the video, or where it first lost the
                                     face for good after tracking it (fell back to scanning; recordings made by
                                     run_rig.py stop there), and the share of the video it held
Several logs of the same model are averaged (mean and standard deviation per metric). The model is read
from the preview log (or give LABEL=path).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ON_TARGET_DEG = 3.0
SETTLE_HOLD_S = 0.5
FLASH_JUMP = 60.0          # mean-brightness rise (0-255) that marks the white flash in the camera view


def load_truth(path: Path):
    rows = list(csv.DictReader(open(path, newline="")))
    fps = (len(rows) - 1) / float(rows[-1]["t_s"]) if float(rows[-1]["t_s"]) else 30.0
    ax = np.array([float(r["angle_x_deg"]) for r in rows])
    ay = np.array([float(r["angle_y_deg"]) for r in rows])
    vis = np.array([r["visible"] == "1" for r in rows])
    seg = [r["segment"] for r in rows]
    end_flash = next((i for i in range(len(rows) - 1, 0, -1) if rows[i]["segment"] == "end" and rows[i]["visible"] == "0"
                      and rows[i - 1]["visible"] == "1"), None)
    # The opening sync flash: frame 0, or after the lead hold in the pause-and-lock layout
    flash = next((i for i, r in enumerate(rows) if r.get("flash") == "1"), 0)
    return {"fps": round(fps), "ax": ax, "ay": ay, "visible": vis, "segment": seg, "n": len(rows),
            "end_flash": end_flash, "flash": flash}


def load_log(path: Path):
    rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    rows = [r for r in rows if "time_us" in r and "pan" in r]
    rows.sort(key=lambda r: r["time_us"])
    return rows


def model_of(path: Path) -> str | None:
    prev = path.with_name(path.name.replace(".jsonl", ".preview.jsonl"))
    if prev.exists():
        for line in prev.read_text().splitlines():
            if line.strip():
                return json.loads(line).get("model")
    return None


def flash_times(path: Path) -> list[float]:
    """Board times (s) at which the camera recording turns white (the video's sync flashes)."""
    import cv2
    video = path.with_suffix(".mp4")
    prev = path.with_name(path.name.replace(".jsonl", ".preview.jsonl"))
    if not video.exists() or not prev.exists():
        return []
    meta = [json.loads(l) for l in prev.read_text().splitlines() if l.strip()]
    cap = cv2.VideoCapture(str(video))
    bright = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        bright.append(float(f.mean()))
    n = min(len(bright), len(meta))
    if n < 10:
        return []
    b = np.array(bright[:n])
    base = np.median(b)
    on = b > base + FLASH_JUMP
    starts = [i for i in range(n) if on[i] and (i == 0 or not on[i - 1])]
    return [meta[i]["time_us"] / 1e6 for i in starts]


def xcorr_sync(log, truth) -> float:
    """Board time of video frame 0 that best lines the mount's pan up with the target's horizontal angle. Works
    whether the recording started before the video or part-way through it (a paused, resumed video); the
    result includes the tracker's lag behind the target."""
    fps = truth["fps"]
    t = np.array([r["time_us"] / 1e6 for r in log])
    pan = np.array([r["pan"] for r in log])
    # Only frames where the tracker is following the face: scanning sweeps have nothing to do with the target's path
    locked = np.array([r["state"] == "TRACK" and r.get("target") is not None for r in log], dtype=float)
    grid = np.arange(t[0], t[-1], 1 / fps)
    p = np.interp(grid, t, pan)
    w = np.interp(grid, t, locked) > 0.5
    a = truth["ax"]
    L, n, min_overlap = len(p), len(a), int(8 * fps)
    best, best_o = -1.0, 0
    for o in range(-(L - min_overlap), n - min_overlap):     # o: video frame shown at the recording's first sample
        j0, j1 = max(0, -o), min(L, n - o)
        if j1 - j0 < min_overlap:
            continue
        m = w[j0:j1]
        if m.sum() < min_overlap:
            continue
        x, y = p[j0:j1][m], a[o + j0:o + j1][m]
        sx, sy = x.std(), y.std()
        if sx < 1e-6 or sy < 1e-6:
            continue
        c = abs(float(np.mean((x - x.mean()) * (y - y.mean())) / (sx * sy)))
        if c > best:
            best, best_o = c, o
    return grid[0] - best_o / fps


def analyse(path: Path, truth, label: str | None) -> dict:
    log = load_log(path)
    if len(log) < 20:
        raise SystemExit(f"{path}: too few telemetry rows")
    # Sync: line the mount's motion up with the target's path (works from any starting point), then refine it with
    # a white flash in the camera recording if one falls where the opening or closing flash should be
    t_motion = xcorr_sync(log, truth)
    t0, sync, drift = t_motion, "motion (cross-correlation; includes the tracker's lag)", None
    flashes = []
    for tf in flash_times(path):
        for name, frame in (("opening", truth["flash"]), ("closing", truth["end_flash"])):
            if frame is not None and abs(tf - frame / truth["fps"] - t_motion) < 1.5:
                flashes.append((name, tf - frame / truth["fps"]))
    if flashes:
        t0, sync = flashes[0][1], f"{flashes[0][0]} flash"
        if len(flashes) > 1:
            drift = round(flashes[-1][1] - flashes[0][1], 3)
    fps = truth["fps"]
    t = np.array([r["time_us"] / 1e6 for r in log])
    k = np.round((t - t0) * fps).astype(int)
    inside = (k >= 0) & (k < truth["n"])
    log = [r for r, ok in zip(log, inside) if ok]
    t, k = t[inside], k[inside]
    dt = np.diff(np.append(t, t[-1] + np.median(np.diff(t))))
    pan = np.array([r["pan"] for r in log])
    tilt = np.array([r["tilt"] for r in log])
    seg = [truth["segment"][i] for i in k]
    vis = truth["visible"][k]
    ax, ay = truth["ax"][k], truth["ay"][k]
    locked = np.array([r["state"] == "TRACK" and r.get("target") is not None for r in log])
    detected = np.array([(r.get("face_count") or 0) > 0 for r in log])

    # Rest direction: last 2 s of the opening hold (face at the centre): the first run of "hold" frames
    first_hold = next((j for j, s in enumerate(truth["segment"]) if s == "hold"), 0)
    hold_end = next((j for j in range(first_hold, truth["n"]) if truth["segment"][j] != "hold"), truth["n"])
    hold = [i for i, s in enumerate(seg) if s == "hold" and k[i] < hold_end]
    hold = [i for i in hold if t[i] >= t[hold[-1]] - 2] if hold else []
    pan0 = float(np.median(pan[hold])) if hold else float(np.median(pan))
    tilt0 = float(np.median(tilt[hold])) if hold else float(np.median(tilt))

    def fit(axis_seg: str, mount, target, rest):
        idx = [i for i, s in enumerate(seg) if s == axis_seg]
        if len(idx) < 10 or np.std(target[idx]) < 1:
            return 1.0
        slope = float(np.polyfit(target[idx], mount[idx] - rest, 1)[0])
        return slope if abs(slope) > 0.2 else 1.0
    sx, sy = fit("sine-x-slow", pan, ax, pan0), fit("sine-y-slow", tilt, ay, tilt0)
    # Mount direction in the target's frame (signs from the fit; scale kept at 1 so a geometry error shows)
    mx = (pan - pan0) * math.copysign(1, sx)
    my = (tilt - tilt0) * math.copysign(1, sy)
    err = np.hypot(mx - ax, my - ay)

    def metrics(mask) -> dict:
        w = dt[mask & vis]
        if w.sum() == 0:
            return {}
        e = err[mask & vis]
        hidden = mask & ~vis
        return {
            "visible_s": round(float(w.sum()), 2),
            "rms_error_deg": round(float(math.sqrt(np.sum(w * e * e) / w.sum())), 2),
            "median_error_deg": round(float(np.median(e)), 2),
            "time_on_target": round(float(np.sum(w * (e < ON_TARGET_DEG)) / w.sum()), 3),
            "lock_ratio": round(float(np.sum(w * locked[mask & vis]) / w.sum()), 3),
            "detect_ratio": round(float(np.sum(w * detected[mask & vis]) / w.sum()), 3),
            "false_track_s": round(float(np.sum(dt[hidden] * locked[hidden])), 2),
        }

    names = [s for s in dict.fromkeys(seg) if s not in ("sync", "transition", "lock")]
    per_segment = {s: metrics(np.array([x == s for x in seg])) for s in names}
    overall = metrics(np.array([s not in ("sync", "lock") for s in seg]))

    # Occlusion: reappearance -> next lock
    reacquire = []
    occ = [i for i, s in enumerate(seg) if s == "occlusion"]
    if occ:
        back = next((i for i in occ if vis[i] and i > 0 and not vis[i - 1]), None)
        if back is not None:
            lock_i = next((j for j in range(back, len(seg)) if locked[j]), None)
            if lock_i is not None:
                reacquire.append(round(float(t[lock_i] - t[back]), 2))
    # Steps: each jump -> within 3 deg for SETTLE_HOLD_S
    settle = []
    step_idx = [i for i, s in enumerate(seg) if s == "steps"]
    jumps = [i for i in step_idx if i > 0 and (abs(ax[i] - ax[i - 1]) > 2 or abs(ay[i] - ay[i - 1]) > 2)]
    for j in jumps:
        end = next((m for m in step_idx if m > j and (abs(ax[m] - ax[m - 1]) > 2 or abs(ay[m] - ay[m - 1]) > 2)), step_idx[-1])
        for m in range(j, end):
            if all(err[q] < ON_TARGET_DEG for q in range(m, end) if t[q] - t[m] <= SETTLE_HOLD_S) and t[end] - t[m] >= SETTLE_HOLD_S:
                settle.append(round(float(t[m] - t[j]), 2))
                break
        else:
            settle.append(None)
    # Where the run ended: the first fall-back to scanning after the first lock (the trial stops there), or the
    # end of the video
    lost_at, lost_segment = None, None
    # A lock carried over from before the video (through the opening flash) doesn't count: only from the hold on
    first_lock = next((i for i in range(len(log)) if locked[i] and seg[i] not in ("sync", "lock")), None)
    if first_lock is not None:
        lost = next((i for i in range(first_lock, len(log)) if log[i]["state"] == "SCAN"), None)
        if lost is not None:
            # Report where detection stopped (the last lock before the fall-back), not where the tracker gave up
            # 3 s later
            last = next((i for i in range(lost - 1, first_lock - 1, -1) if locked[i]), lost)
            lost_at, lost_segment = round(float(k[lost] / fps), 1), seg[last]
    video_s = truth["n"] / fps
    span = t[-1] - t[0]
    return {
        "lost_at_video_s": lost_at, "lost_in_segment": lost_segment,
        "held_fraction": round((lost_at if lost_at is not None else min(video_s, float(k[-1] / fps))) / video_s, 3),
        "completed": bool(lost_at is None and k[-1] >= truth["n"] - fps),
        "log": str(path), "label": label or model_of(path) or path.stem, "sync": sync,
        "end_flash_timing_error_s": None if drift is None else round(drift, 3),
        "rest_pan_deg": round(pan0, 2), "rest_tilt_deg": round(tilt0, 2),
        "scale_pan": round(sx, 2), "scale_tilt": round(sy, 2),
        "loop_fps": round(len(t) / span, 1) if span else None,
        "overall": overall, "segments": per_segment,
        "reacquire_s": reacquire, "step_settle_s": settle,
    }


def combine(runs: list[dict]) -> dict:
    """Mean and standard deviation over trials of one model."""
    def stat(values):
        v = [x for x in values if x is not None]
        if not v:
            return None
        return {"mean": round(statistics.mean(v), 3), "std": round(statistics.stdev(v), 3) if len(v) > 1 else 0.0, "n": len(v)}
    keys = ["rms_error_deg", "median_error_deg", "time_on_target", "lock_ratio", "detect_ratio", "false_track_s"]
    out = {"trials": len(runs), "loop_fps": stat([r["loop_fps"] for r in runs]),
           "held_fraction": stat([r["held_fraction"] for r in runs]),
           "completed": sum(1 for r in runs if r["completed"]),
           "lost_in": [r["lost_in_segment"] for r in runs if r["lost_in_segment"]],
           "overall": {k: stat([r["overall"].get(k) for r in runs]) for k in keys},
           "reacquire_s": stat([x for r in runs for x in r["reacquire_s"]]),
           "step_settle_s": stat([x for r in runs for x in r["step_settle_s"]]), "segments": {}}
    for s in runs[0]["segments"]:
        out["segments"][s] = {k: stat([r["segments"].get(s, {}).get(k) for r in runs]) for k in ("rms_error_deg", "lock_ratio")}
    return out


def table(models: dict) -> str:
    def f(x, d=2):
        return "—" if x is None else (f"{x['mean']:.{d}f} ± {x['std']:.{d}f}" if x["n"] > 1 else f"{x['mean']:.{d}f}")
    head = ("| Model | Trials | Completed | Share of video held | Lost in | Loop fps | RMS error (deg) | Slow / mid / fast sine RMS (deg) | Time on target | Lock ratio | "
            "Reacquire (s) | Step settle (s) | False tracking while hidden (s) |")
    lines = [head, "|" + "---|" * (head.count("|") - 1)]
    for name, m in models.items():
        sines = " / ".join(f((m["segments"].get(f"sine-x-{s}") or {}).get("rms_error_deg"), 1) for s in ("slow", "mid", "fast"))
        o = m["overall"]
        lost = ", ".join(m["lost_in"]) or "—"
        lines.append(f"| {name} | {m['trials']} | {m['completed']}/{m['trials']} | {f(m['held_fraction'])} | {lost} | "
                     f"{f(m['loop_fps'], 1)} | {f(o['rms_error_deg'])} | {sines} | "
                     f"{f(o['time_on_target'])} | {f(o['lock_ratio'])} | {f(m['reacquire_s'])} | {f(m['step_settle_s'])} | "
                     f"{f(o['false_track_s'])} |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logs", nargs="+", help="live-*.jsonl, optionally LABEL=path")
    ap.add_argument("--truth", type=Path, default=ROOT / "data/rig/target.csv")
    ap.add_argument("--out", type=Path, help="write <out>.json (every run and the per-model summary) and <out>.md")
    args = ap.parse_args()
    truth = load_truth(args.truth)
    runs = []
    for item in args.logs:
        label, _, path = item.rpartition("=") if "=" in item and not Path(item).exists() else (None, "", item)
        r = analyse(Path(path), truth, label or None)
        runs.append(r)
        o = r["overall"]
        held = "completed" if r["completed"] else f"lost at {r['lost_at_video_s']} s ({r['lost_in_segment']})"
        print(f"{r['label']}: {Path(path).name} {held}; sync {r['sync']}, {r['loop_fps']} fps, RMS {o.get('rms_error_deg')} deg, "
              f"on target {o.get('time_on_target')}, lock {o.get('lock_ratio')}, reacquire {r['reacquire_s']}, "
              f"settle {r['step_settle_s']} (pan scale {r['scale_pan']}, tilt scale {r['scale_tilt']})")
    by_model = defaultdict(list)
    for r in runs:
        by_model[r["label"]].append(r)
    models = {k: combine(v) for k, v in by_model.items()}
    md = table(models)
    print(md)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.with_suffix(".json").write_text(json.dumps({"runs": runs, "models": models}, indent=1))
        args.out.with_suffix(".md").write_text(md + "\n")


if __name__ == "__main__":
    main()
