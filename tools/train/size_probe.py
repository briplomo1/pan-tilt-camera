"""Size probe (docs/EXPERIMENT_PLAN.md §0.1, TODO CP5): the input size every S / Y / P row uses is the
largest at which S-PC detects within the latency budget on the board. This task builds the S-PC
packages to measure; the board part is deploy.py + run_bench.py on each.

    python tools/aws/tasks.py run size-probe --wait
    # then, per size:  python tools/models/deploy.py <probe>/<W>x<H>/S-PC
    #                  python tools/bench/run_bench.py <images> --expect-row S-PC --tag probe_<W>x<H>

Each package is the pretrained SCRFD-0.5GF (normalisation folded), T1 PTQ per-channel calibrated on
a slice of A-cal, through the production quantize path: what the latency of a trained S-PC will be
(latency doesn't depend on the weights). Output: probe/<W>x<H>/S-PC/ and probe/<W>x<H>/quantize.json.
"""
from __future__ import annotations

import argparse
import json
import shutil

from tools.train import env, quantize

SIZES = [(128, 96), (160, 128), (224, 160), (320, 256)]   # multiples of 32 (stride-32 heads)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--calibration", type=int, default=128, help="A-cal images per size")
    args = parser.parse_args()

    out = env.output_dir()
    summary = {}
    for w, h in SIZES:
        quantize.main(["--row", "S-PC", "--pretrained", "--input-wh", str(w), str(h), "--limit", str(args.calibration),
                       "--skip-wider-val", "--workers", "4"])
        target = out / "probe" / f"{w}x{h}"
        if target.exists():
            shutil.rmtree(target)
        target.mkdir(parents=True)
        shutil.move(str(out / "models" / "S-PC"), str(target / "S-PC"))
        shutil.move(str(out / "quantize_S-PC.json"), str(target / "quantize.json"))
        report = json.loads((target / "quantize.json").read_text())
        summary[f"{w}x{h}"] = {"tflite_bytes": report["tflite"]["bytes"],
                               "sim_int8_ap50_slice": report["sim_int8"]["a_test"]["ap50"]}
        print(f"{w}x{h}: {summary[f'{w}x{h}']}", flush=True)
    (out / "size_probe.json").write_text(json.dumps({"run": env.run_info(), "sizes": summary}, indent=2))


if __name__ == "__main__":
    main()
