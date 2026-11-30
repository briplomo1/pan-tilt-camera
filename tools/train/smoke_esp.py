"""Toolchain smoke test, ESP-DL path (docs/EXPERIMENT_PLAN.md §0.2 E1/E2), as a Fargate task:

    python tools/aws/tasks.py run smoke-esp --wait

The tiny detector (tools/train/tiny.py) is exported to ONNX and quantized by ESP-PPQ for the
ESP32-S3, the way the Pico rows will be:
    E1  espdl_quantize_onnx, espdl_setting(), calib_algorithm = "mse"
    E2  the same + TQT (tqt_optimization, steps / lr / block_size / int_lambda as in §0.2)
Both export an .espdl. For each it records the file size, the output agreement between the float
ONNX model (onnxruntime) and ESP-PPQ's quantized simulation (SNR in dB), and that every scale ESP-PPQ
chose is a power of two. Writes smoke_esp.json and the .espdl files to the task's output (S3).
"""
from __future__ import annotations

import json
import math
import time

import numpy as np
import torch

from tools.train import env, tiny

CALIBRATION_IMAGES = 64
TQT = {"steps": 100, "lr": 1e-5, "block_size": 2, "int_lambda": 0.25, "is_scale_trainable": True}   # smoke: fewer steps


def export_onnx(path) -> None:
    model = tiny.make()
    torch.onnx.export(model, (tiny.images(1, 0),), str(path), opset_version=13,
                      input_names=["input"], output_names=["scores", "boxes"], do_constant_folding=True)


def calibration_loader() -> list[torch.Tensor]:
    return [tiny.images(1, 100 + i) for i in range(CALIBRATION_IMAGES)]


def snr_db(reference: np.ndarray, test: np.ndarray) -> float:
    noise = float(np.sum((reference - test) ** 2))
    signal = float(np.sum(reference ** 2))
    return 99.0 if noise == 0 else 10 * math.log10(signal / noise)


def quantize(onnx_path, espdl_path, tqt: bool):
    from esp_ppq import QuantizationSettingFactory
    from esp_ppq.api import espdl_quantize_onnx

    setting = QuantizationSettingFactory.espdl_setting()
    setting.quantize_activation_setting.calib_algorithm = "mse"   # same criterion as T1 (§0.2 E1)
    if tqt:
        setting.tqt_optimization = True
        s = setting.tqt_optimization_setting
        for key, value in TQT.items():
            setattr(s, key, value)
        s.collecting_device = "cpu"
    return espdl_quantize_onnx(
        onnx_import_file=str(onnx_path), espdl_export_file=str(espdl_path),
        calib_dataloader=calibration_loader(), calib_steps=CALIBRATION_IMAGES,
        input_shape=list(tiny.INPUT_SHAPE), target="esp32s3", num_of_bits=8,
        collate_fn=lambda x: x.to("cpu"), setting=setting, device="cpu",
        error_report=True, skip_export=False, export_test_values=False, verbose=1)


def compare(graph, onnx_path, n: int = 16) -> dict:
    import onnxruntime as ort
    from esp_ppq.executor import TorchExecutor

    executor = TorchExecutor(graph=graph, device="cpu")
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    snrs: dict[str, list[float]] = {}
    for i in range(n):
        x = tiny.images(1, 5000 + i)
        ref = session.run(None, {"input": x.numpy()})
        quant = [t.detach().cpu().numpy() for t in executor.forward(inputs=x)]
        for k, (r, q) in enumerate(zip(ref, quant)):
            snrs.setdefault(f"output{k}", []).append(snr_db(r, q.reshape(r.shape)))
    return {k: round(float(np.mean(v)), 2) for k, v in snrs.items()}


def scales_power_of_two(graph) -> dict:
    checked = bad = 0
    for op in graph.operations.values():
        config = getattr(op, "config", None)
        if config is None:
            continue
        for tqc in config.input_quantization_config + config.output_quantization_config:
            scale = getattr(tqc, "scale", None)
            if scale is None or not getattr(tqc, "state", None) or "ACTIVATED" not in str(tqc.state):
                continue
            for s in torch.as_tensor(scale).flatten().tolist():
                checked += 1
                if s <= 0 or abs(math.log2(s) - round(math.log2(s))) > 1e-6:
                    bad += 1
    return {"scales_checked": checked, "not_power_of_two": bad}


def main() -> None:
    env.preflight()
    out = env.output_dir()
    onnx_path = out / "tiny.onnx"
    export_onnx(onnx_path)
    report = {"run": env.run_info(), "input_shape": list(tiny.INPUT_SHAPE), "tqt_settings_smoke": TQT,
              "variants": {}}
    for name, tqt in (("E1-ptq", False), ("E2-tqt", True)):
        started = time.time()
        entry: dict = {"tqt": tqt}
        espdl = out / f"tiny_{name}.espdl"
        try:
            graph = quantize(onnx_path, espdl, tqt)
            entry["espdl_bytes"] = espdl.stat().st_size
            entry["snr_db"] = compare(graph, onnx_path)
            entry["scales"] = scales_power_of_two(graph)
            entry["ok"] = (espdl.stat().st_size > 0 and entry["scales"]["scales_checked"] > 0
                           and entry["scales"]["not_power_of_two"] == 0 and min(entry["snr_db"].values()) > 10)
        except Exception as e:
            import traceback

            entry["ok"] = False
            entry["error"] = f"{type(e).__name__}: {e}"
            entry["traceback"] = traceback.format_exc()[-3000:]
        entry["seconds"] = round(time.time() - started, 1)
        report["variants"][name] = entry
        print(f"{name}: {'OK' if entry['ok'] else 'FAIL'} snr {entry.get('snr_db', entry.get('error'))}", flush=True)

    report["ok"] = all(v["ok"] for v in report["variants"].values())
    text = json.dumps(report, indent=2, default=str)
    (out / "smoke_esp.json").write_text(text)
    print(text)
    if not report["ok"]:
        raise SystemExit("smoke-esp: some variants failed (see smoke_esp.json)")


if __name__ == "__main__":
    main()
