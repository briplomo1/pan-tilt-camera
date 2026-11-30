"""Toolchain smoke test, TFLite Micro path (docs/EXPERIMENT_PLAN.md §0.2 T1/T2), as a Fargate task:

    python tools/aws/tasks.py run smoke-tflm --wait

The tiny detector (tools/train/tiny.py) goes through all four TFLM variants: PTQ (T1) and QAT (T2),
each with per-channel and per-tensor weights, exactly as the real rows will:
    torch.export -> prepare_pt2e / prepare_qat_pt2e (litert-torch's PT2EQuantizer)
    -> calibrate (PTQ) or a short fine-tune (QAT) -> convert_pt2e -> litert_torch.convert -> .tflite

For each variant it records what the device will get and whether it matches PyTorch:
  * operators, split into those ESP-NN accelerates and those on TFLM reference kernels; no float kernels
    (only the edge QUANTIZE / DEQUANTIZE may touch float), int8 weights
  * input / output tensor types and layout (NHWC wanted: the camera frame is HWC)
  * weight scales per conv: per-channel or per-tensor, as configured
  * fidelity: |PyTorch fake-quant - TFLite reference kernels| in output quantization steps
    (gate: mean <= 1 step, >= 99.9 % of values within 1 step)
Writes smoke_tflm.json and the four .tflite files to the task's output (S3).
"""
from __future__ import annotations

import json
import time

import numpy as np
import torch

from tools.train import env, pt2e, tiny

# esp-tflite-micro's ESP-NN optimised kernels; every other builtin runs on TFLM reference code
ESP_NN_OPS = {"CONV_2D", "DEPTHWISE_CONV_2D", "FULLY_CONNECTED", "ADD", "MUL", "AVERAGE_POOL_2D", "MAX_POOL_2D",
              "SOFTMAX"}
CALIBRATION_IMAGES = 64
QAT_STEPS = 40


def quantize(model: torch.nn.Module, per_channel: bool, qat: bool) -> torch.nn.Module:
    """The real rows' sequence (tools/train/pt2e.py): QAT also freezes observers and BN statistics."""
    m = pt2e.prepare(model, tiny.images(1, 0), per_channel=per_channel, qat=qat)
    if not qat:
        with torch.no_grad():
            for i in range(0, CALIBRATION_IMAGES, 8):
                m(tiny.images(8, 100 + i))
        return pt2e.convert(m, qat=False)

    teacher = tiny.make()          # the float model's own outputs are the training target
    opt = torch.optim.SGD(m.parameters(), lr=1e-3, momentum=0.9)
    for step in range(QAT_STEPS):
        if step == QAT_STEPS // 3:
            pt2e.freeze_bn_stats(m)
        if step == QAT_STEPS * 2 // 3:
            pt2e.freeze_observers(m)
        x = tiny.images(8, 1000 + step)
        with torch.no_grad():
            target = teacher(x)
        loss = sum(torch.nn.functional.mse_loss(o, t) for o, t in zip(m(x), target))
        opt.zero_grad()
        loss.backward()
        opt.step()
    return pt2e.convert(m, qat=True)


def interpreter(model_bytes: bytes):
    """TFLite reference kernels, no XNNPACK delegate: the closest PC match to TFLM + ESP-NN (ESP-NN is
    written to match the reference kernels bit for bit)."""
    from ai_edge_litert.interpreter import Interpreter, OpResolverType

    interp = Interpreter(model_content=model_bytes, experimental_op_resolver_type=OpResolverType.BUILTIN_REF)
    interp.allocate_tensors()
    return interp


def inspect(model_bytes: bytes) -> tuple[dict, object]:
    interp = interpreter(model_bytes)
    ops = interp._get_ops_details()
    names = [op["op_name"] for op in ops]
    tensors = {t["index"]: t for t in interp.get_tensor_details()}
    weights = []
    for op in ops:
        if op["op_name"] in ("CONV_2D", "DEPTHWISE_CONV_2D", "FULLY_CONNECTED") and len(op["inputs"]) > 1:
            w = tensors[op["inputs"][1]]
            scales = w.get("quantization_parameters", {}).get("scales", [])
            weights.append({"op": op["op_name"], "shape": [int(s) for s in w["shape"]],
                            "dtype": str(np.dtype(w["dtype"])), "scales": len(scales),
                            "distinct_scales": int(len(np.unique(scales))) if len(scales) else 0})
    float_kernels = sorted({op["op_name"] for op in ops if op["op_name"] not in ("QUANTIZE", "DEQUANTIZE")
                            and any(tensors[i]["dtype"] == np.float32 for i in op["outputs"] if i >= 0)})
    report = {
        "bytes": len(model_bytes),
        "op_counts": {o: names.count(o) for o in sorted(set(names))},
        "ops_esp_nn": sorted({o for o in names if o in ESP_NN_OPS}),
        "ops_reference_kernels": sorted({o for o in names if o not in ESP_NN_OPS}),
        "float_kernels": float_kernels,          # must be empty: everything but the edge q/dq runs in int8
        "inputs": [{"shape": [int(s) for s in d["shape"]], "dtype": str(np.dtype(d["dtype"]))}
                   for d in interp.get_input_details()],
        "outputs": [{"shape": [int(s) for s in d["shape"]], "dtype": str(np.dtype(d["dtype"]))}
                    for d in interp.get_output_details()],
        "conv_weights": weights,
    }
    return report, interp


def fidelity(torch_model: torch.nn.Module, interp, n: int = 16) -> dict:
    """PyTorch fake-quant vs the TFLite interpreter (reference kernels), per output, in units of that
    output's own quantization step. Inputs are quantized with the model's input scale / zero point,
    exactly as the device feeds pixels."""
    inp = interp.get_input_details()[0]
    in_scale, in_zero = inp["quantization"]
    outs = interp.get_output_details()
    with torch.no_grad():
        refs, lites = [], []
        for i in range(n):
            x = tiny.images(1, 5000 + i)
            nhwc = x.permute(0, 2, 3, 1).numpy()
            if inp["dtype"] == np.int8:
                nhwc = np.clip(np.round(nhwc / in_scale + in_zero), -128, 127).astype(np.int8)
            interp.set_tensor(inp["index"], nhwc)
            interp.invoke()
            lite = []
            for o in outs:
                raw = interp.get_tensor(o["index"]).astype(np.float32)
                scale, zero = o["quantization"]
                lite.append((raw - zero) * scale if scale else raw)
            refs.append([r.permute(0, 2, 3, 1).numpy() for r in torch_model(x)])   # torch NCHW -> NHWC
            lites.append(lite)
    per_output = []
    for k, ref0 in enumerate(refs[0]):
        match = next(j for j, o in enumerate(outs) if tuple(o["shape"]) == ref0.shape)
        step = outs[match]["quantization"][0] or 1.0
        diff = np.abs(np.stack([l[match] for l in lites]) - np.stack([r[k] for r in refs]))
        per_output.append({"shape": list(ref0.shape), "step": float(step), "max_abs": float(diff.max()),
                           "max_steps": float(diff.max() / step), "mean_steps": float(diff.mean() / step),
                           "within_1_step": float((diff <= step * 1.0001).mean())})
    # Gate (docs/EXPERIMENT_PLAN.md Phase 3): mean |diff| <= 1 step; and at least 99.9 % of values within
    # one step. QAT can leave a few values 2 steps off: BN is folded into the weights before int8
    # rounding, so a handful of values round differently from the training-time simulation.
    worst = max(o["max_steps"] for o in per_output)
    mean = max(o["mean_steps"] for o in per_output)
    within = min(o["within_1_step"] for o in per_output)
    return {"outputs": per_output, "max_steps": float(worst), "mean_steps": float(mean),
            "within_1_step": float(within), "ok": bool(mean <= 1.0 and within >= 0.999)}


def main() -> None:
    env.preflight()
    out = env.output_dir()
    model = tiny.make()
    report = {"run": env.run_info(), "input_shape": list(tiny.INPUT_SHAPE), "variants": {}}
    with torch.no_grad():
        report["float_outputs"] = [list(o.shape) for o in model(tiny.images(1, 0))]

    for name, per_channel, qat in (("T1-per-channel", True, False), ("T1-per-tensor", False, False),
                                   ("T2-per-channel", True, True), ("T2-per-tensor", False, True)):
        started = time.time()
        entry: dict = {"per_channel": per_channel, "qat": qat}
        try:
            q = quantize(tiny.make(), per_channel, qat)
            path = out / f"tiny_{name}.tflite"
            sample = tiny.images(1, 0).permute(0, 2, 3, 1).contiguous()
            info, interp = inspect(pt2e.to_tflite(q, sample, per_channel, qat, path))
            entry.update(info)
            entry["fidelity"] = fidelity(q, interp)
            convs = info["conv_weights"]
            int8 = bool(convs) and all(w["dtype"] == "int8" for w in convs) and not info["float_kernels"]
            if per_channel:
                granularity = all(w["distinct_scales"] > 1 for w in convs if w["shape"][0] > 1 and w["op"] == "CONV_2D")
            else:
                granularity = all(w["distinct_scales"] == 1 for w in convs)
            entry["int8_ok"] = int8
            entry["weights_ok"] = granularity
            entry["ok"] = entry["fidelity"]["ok"] and int8 and granularity
        except Exception as e:
            import traceback

            entry["ok"] = False
            entry["error"] = f"{type(e).__name__}: {e}"
            entry["traceback"] = traceback.format_exc()[-3000:]
        entry["seconds"] = round(time.time() - started, 1)
        report["variants"][name] = entry
        print(f"{name}: {'OK' if entry['ok'] else 'FAIL'} "
              f"{entry.get('fidelity', {}).get('max_steps', '-')} steps, ops {entry.get('ops', entry.get('error'))}",
              flush=True)

    report["ok"] = all(v["ok"] for v in report["variants"].values())
    text = json.dumps(report, indent=2, default=str)
    (out / "smoke_tflm.json").write_text(text)
    print(text)
    if not report["ok"]:
        raise SystemExit("smoke-tflm: some variants failed (see smoke_tflm.json)")


if __name__ == "__main__":
    main()
