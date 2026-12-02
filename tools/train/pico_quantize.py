"""P-PTQ / P-TQT: ESP-PPQ quantization of the P-F ONNX (docs/EXPERIMENT_PLAN.md §0.2 E1 / E2) into a
deployable models/<row>/ package (.espdl + manifest). A SageMaker job in the esp image:

    python tools/aws/jobs.py run quant-P-PTQ --wait      # --row P-PTQ
    python tools/aws/jobs.py run quant-P-TQT --wait      # --row P-TQT
    python -m tools.train.pico_quantize --row P-PTQ --limit 16 --skip-wider-val     # local smoke

E1: espdl_quantize_onnx(target esp32s3, 8 bits, QuantizationSettingFactory.espdl_setting()) with
    calib_algorithm = "mse"; calibration on A-cal (500 images, batches of 32) through the device
    pipeline. No equalization (esp-detection's own script adds it; §0.2 allows no PTQ refinement).
E2: E1 + TrainedQuantizationThresholdPass with the recipe's tqt settings (labels unused).
Scales are power-of-two per-tensor (checked). Accuracy: ESP-PPQ's quantized executor (simulated int8)
with ESP-DL's ESPDet decoding and post-processing, on A-val-op (operating threshold), A-test and full
WIDER val; P-F's float numbers carried over. Output: models/<row>/, quantize_<row>.json, recipe.json.
"""
from __future__ import annotations

import argparse
import json
import math
import time

import torch

from tools.train import data, env, evaluate, recipe
from tools.train.models import espdet
from tools.train.smoke_esp import scales_power_of_two

QUANT_TEXT = {"espdl_ptq": "E1 PTQ w8a8 pot per-tensor", "espdl_tqt": "E2 TQT w8a8 pot per-tensor"}


def calibration_batches(ds: data.Faces, batch: int, workers: int) -> list[torch.Tensor]:
    return [((images.float() - espdet.MEAN) / espdet.STD) for images, _ in
            data.loader(ds, batch, shuffle=False, workers=workers)]


def quantize(onnx_path, espdl_path, batches, r: dict, tqt: bool, device: str, input_hw: tuple[int, int]):
    from esp_ppq import QuantizationSettingFactory
    from esp_ppq.api import espdl_quantize_onnx

    setting = QuantizationSettingFactory.espdl_setting()
    setting.quantize_activation_setting.calib_algorithm = "mse"
    if tqt:
        setting.tqt_optimization = True
        s = setting.tqt_optimization_setting
        for key, value in r["tqt"].items():
            setattr(s, key, value)
        s.collecting_device = device
    h, w = input_hw
    return espdl_quantize_onnx(
        onnx_import_file=str(onnx_path), espdl_export_file=str(espdl_path), calib_dataloader=batches,
        calib_steps=len(batches), input_shape=[1, 3, h, w], target="esp32s3", num_of_bits=8,
        collate_fn=lambda x: x.to(device), setting=setting, device=device, error_report=False,
        skip_export=False, export_test_values=False, verbose=0)


def ppq_runner(graph, device: str):
    """ESP-PPQ's quantized executor, one image at a time (the export has batch 1), outputs in
    esp-detection's order (box0, score0, ...)."""
    from esp_ppq.executor import TorchExecutor

    executor = TorchExecutor(graph=graph, device=device)

    def run(images: torch.Tensor) -> tuple[torch.Tensor, ...]:
        per_output = [[] for _ in espdet.OUTPUT_NAMES]
        for image in images:
            x = ((image[None].float() - espdet.MEAN) / espdet.STD).to(device)
            outs = executor.forward(inputs=x, output_names=list(espdet.OUTPUT_NAMES))
            for k, o in enumerate(outs):
                per_output[k].append(o.detach().float().cpu())
        return tuple(torch.cat(o) for o in per_output)
    return run


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--row", required=True)
    parser.add_argument("--limit", type=int, help="first N images of each split (smoke runs only)")
    parser.add_argument("--skip-wider-val", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)

    env.preflight()
    r = recipe.load(args.row)
    if r["method"] not in QUANT_TEXT:
        raise SystemExit(f"{args.row}: pico_quantize handles the E1 / E2 rows")
    if args.limit:
        r["tqt"]["steps"] = min(r["tqt"]["steps"], 20)
        r["ptq"]["batch"] = max(1, args.limit // 4)        # ESP-PPQ wants >= 2 calibration batches
    out = env.output_dir()
    recipe.save(r, out)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    workers = args.workers if device == "cuda" else 0
    w, h = r["input_wh"]
    started = time.time()

    float_dir = env.input_dir("float")
    onnx_path = float_dir / "P-F.onnx"
    float_report_path = float_dir / "float_P-F.json"
    float_report = json.loads(float_report_path.read_text()) if float_report_path.exists() else {}
    if float_report.get("smoke") and not args.limit:
        raise SystemExit("P-F's last run was a smoke run; quantize only a full P-F")
    root = env.input_dir("data")
    cal_ds = data.Faces(root, [r["ptq"]["calibration"]], (w, h), augment=False)
    valop_ds = data.Faces(root, ["a_val_op"], (w, h), augment=False)
    test_ds = data.Faces(root, ["a_test"], (w, h), augment=False)
    if args.limit:
        for ds in (cal_ds, valop_ds, test_ds):
            ds.keys = data.subset(ds.keys, args.limit)

    folder = out / "models" / args.row
    folder.mkdir(parents=True, exist_ok=True)
    name = f"{args.row.lower().replace('-', '_')}.espdl"
    batches = calibration_batches(cal_ds, r["ptq"]["batch"], workers)
    graph = quantize(onnx_path, folder / name, batches, r, r["method"] == "espdl_tqt", device, (h, w))
    report: dict = {"row": args.row, "run": env.run_info(), "smoke": bool(args.limit), "method": QUANT_TEXT[r["method"]],
                    "calibration_images": sum(len(b) for b in batches), "espdl_bytes": (folder / name).stat().st_size,
                    "scales": scales_power_of_two(graph)}
    if report["scales"]["not_power_of_two"]:
        raise SystemExit(f"{args.row}: {report['scales']['not_power_of_two']} scales are not powers of two")

    runner = ppq_runner(graph, device)
    valop = evaluate.run(runner, espdet.decode, {}, valop_ds, batch=8, workers=workers)
    threshold = evaluate.m.operating_threshold(valop, r["eval"]["max_fp_per_frame"])
    report["sim_int8"] = {"a_val_op": evaluate.summary(valop, threshold, "a_val_op"),
                          "a_test": evaluate.summary(evaluate.run(runner, espdet.decode, {}, test_ds, batch=8,
                                                                  workers=workers), threshold, "a_val_op")}
    if not args.skip_wider_val:
        report["sim_int8"]["wider_val"] = evaluate.wider_val(runner, espdet.decode, {}, env.input_dir("wider_val"),
                                                             (w, h), batch=8, workers=workers)
    report["float"] = {k: float_report.get(k) for k in ("a_val_op", "a_test", "wider_val")}

    manifest = {
        "row": args.row, "backend": "esp-dl", "head": "espdet", "files": [name], "input": [w, h],
        "score_threshold": round(float(threshold), 4), "nms_iou": r["eval"]["nms_iou"],
        "max_detections": r["eval"]["max_detections"], "quantization": QUANT_TEXT[r["method"]], "arena_bytes": 0,
        "source": {"float_checkpoint": "P-F (esp-detection 28de590, tools/train/pico_train.py)",
                   "method": report["method"], "recipe": f"infra/aws/rows/{args.row}.yaml", "job": env.run_info()},
    }
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2))
    from tools.models.manifest import load_row

    load_row(folder)
    report["package"] = folder.relative_to(out).as_posix()
    report["minutes"] = round((time.time() - started) / 60, 1)
    (out / f"quantize_{args.row}.json").write_text(json.dumps(report, indent=2, default=str))
    ap = report["sim_int8"]["a_test"]["ap50"]
    print(f"{args.row}: sim int8 A-test AP50 {ap:.4f}{'' if math.isfinite(ap) else ''}, .espdl {report['espdl_bytes']} B "
          f"({report['minutes']} min)", flush=True)


if __name__ == "__main__":
    main()
