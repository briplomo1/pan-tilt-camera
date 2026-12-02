"""Detection time with the camera running: the deployed model in tracking mode, from telemetry.

    python tools/bench/track_timing.py --seconds 20                     # the deployed model
    python tools/bench/track_timing.py --rows B0 S-PC P-PTQ --seconds 20  # deploy each in turn

Bench mode (run_bench.py) feeds images over USB, so the camera's DMA isn't writing frames into PSRAM while the
model runs. In tracking mode it is, and the model shares PSRAM bandwidth with it. This records every tracker
frame's detection time (pre / infer / post), the loop rate and free internal RAM (Hello before and after),
and writes results/<stamp>_track_<row>.json. The gimbal moves as usual (scanning when no face is in view).
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.link import protocol as p  # noqa: E402
from tools.link.config import PROJECT_ROOT  # noqa: E402
from tools.link.device import DeviceLink  # noqa: E402


def pct(values, q):
    v = sorted(values)
    return v[min(len(v) - 1, int(q * len(v)))] if v else None


def record(port: str | None, seconds: float) -> dict:
    rows, lock = [], threading.Lock()
    with DeviceLink(port) as device:
        hello = device.hello()

        def on(packet: p.Packet) -> None:
            t = p.Telemetry.parse(packet.payload)
            with lock:
                rows.append({"time_us": t.time_us, "state": p.TRACKER_STATES.get(t.state, t.state),
                             "faces": t.face_count, **t.timing.as_dict()})
        device.on(p.Msg.TELEMETRY, on)
        device.subscribe(True)
        time.sleep(seconds)
        device.subscribe(False)
        after = device.hello()
    rows = rows[5:]                                   # skip the first frames after subscribing
    total = [r["total"] / 1000 for r in rows if r.get("total")]
    span = (rows[-1]["time_us"] - rows[0]["time_us"]) / 1e6 if len(rows) > 1 else 0
    def med(k):
        v = [r[k] / 1000 for r in rows if r.get(k)]
        return round(statistics.median(v), 2) if v else None
    return {
        "model": hello.active_model, "frames": len(rows), "seconds": round(span, 1),
        "loop_fps": round((len(rows) - 1) / span, 2) if span else None,
        "detect_median_ms": round(statistics.median(total), 2) if total else None,
        "detect_p95_ms": round(pct(total, 0.95), 2) if total else None,
        "pre_ms": med("pre"), "infer_ms": med("infer"), "post_ms": med("post"),
        "free_internal_before": hello.free_internal, "free_internal_after": after.free_internal,
        "states": {s: sum(1 for r in rows if r["state"] == s) for s in {r["state"] for r in rows}},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port")
    ap.add_argument("--rows", nargs="*", help="deploy and measure each (models/<row>); default: the deployed one")
    ap.add_argument("--seconds", type=float, default=20)
    args = ap.parse_args()
    out_dir = PROJECT_ROOT / "results"
    for row in args.rows or [None]:
        if row:
            cmd = [sys.executable, str(PROJECT_ROOT / "tools/models/deploy.py"), str(PROJECT_ROOT / "models" / row)]
            if args.port:
                cmd += ["--port", args.port]
            done = subprocess.run(cmd, capture_output=True, text=True)
            if "DEPLOY OK" not in done.stdout:
                print(f"{row}: deploy failed\n{done.stdout[-800:]}{done.stderr[-800:]}")
                continue
            time.sleep(3)                             # boot and model load
        r = record(args.port, args.seconds)
        r["row"] = row or r["model"]
        path = out_dir / f"{time.strftime('%Y%m%d-%H%M%S')}_track_{r['row']}.json"
        path.write_text(json.dumps(r, indent=1))
        print(f"{r['row']}: tracking mode, detect median {r['detect_median_ms']} ms (p95 {r['detect_p95_ms']}), "
              f"infer {r['infer_ms']} ms, loop {r['loop_fps']} fps, free internal {r['free_internal_before'] // 1024} -> "
              f"{r['free_internal_after'] // 1024} KB, states {r['states']}")


if __name__ == "__main__":
    main()
