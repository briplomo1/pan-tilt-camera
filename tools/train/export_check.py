"""Export check (TODO CP5): the real S and Y architectures, with their pretrained weights, through the
production quantize path (tools/train/quantize.py) on a few real images, before any GPU training. A
Fargate task (litert-torch has no Windows wheels):

    python tools/aws/tasks.py run export-check --wait

For each row it records whether T1 / T2 produce a fully int8 .tflite, the operators, whether TFLite
Micro has a kernel for each (and which ones ESP-NN accelerates), the size, and the simulated int8 AP50
on the few images (a plumbing check only; the pretrained Y has SiLU weights in a ReLU network).
"""
from __future__ import annotations

import json
import traceback

from tools.train import env, quantize

ROWS = ["S-PC", "S-PT", "S-QC", "Y-PC", "Y-QC"]
# Builtin operators with a TFLite Micro kernel (tflite-micro micro_mutable_op_resolver.h); anything
# else in a graph has to be avoided or added before the row can run on the board
TFLM_OPS = {
    "ADD", "AVERAGE_POOL_2D", "BATCH_TO_SPACE_ND", "CONCATENATION", "CONV_2D", "DEPTHWISE_CONV_2D", "DEQUANTIZE",
    "EXPAND_DIMS", "FULLY_CONNECTED", "GATHER", "HARD_SWISH", "LEAKY_RELU", "LOGISTIC", "MAX_POOL_2D", "MAXIMUM",
    "MEAN", "MINIMUM", "MUL", "PACK", "PAD", "PADV2", "QUANTIZE", "RELU", "RELU6", "RESHAPE", "RESIZE_BILINEAR",
    "RESIZE_NEAREST_NEIGHBOR", "SHAPE", "SLICE", "SOFTMAX", "SPACE_TO_BATCH_ND", "SPLIT", "SPLIT_V", "SQUEEZE",
    "STRIDED_SLICE", "SUB", "TANH", "TRANSPOSE", "UNPACK",
}


def main() -> None:
    env.preflight()
    out = env.output_dir()
    results = {}
    for row in ROWS:
        args = ["--row", row, "--pretrained", "--limit", "48", "--epochs", "1", "--skip-wider-val", "--workers", "4"]
        try:
            quantize.main(args)
            report = json.loads((out / f"quantize_{row}.json").read_text())
            ops = report["tflite"]["op_counts"]
            results[row] = {
                "ok": True, "bytes": report["tflite"]["bytes"], "ops": ops,
                "not_in_tflm": sorted(set(ops) - TFLM_OPS),
                "reference_kernels": report["tflite"]["ops_reference_kernels"],
                "inputs": report["tflite"]["inputs"], "outputs": report["tflite"]["outputs"],
                "input_quantization": report["tflite"]["input_quantization"],
                "sim_int8_ap50_few_images": report["sim_int8"]["a_test"]["ap50"],
            }
            results[row]["ok"] = not results[row]["not_in_tflm"]
        except BaseException as e:      # SystemExit included: record and go on to the next row
            results[row] = {"ok": False, "error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()[-4000:]}
        print(f"{row}: {'OK' if results[row]['ok'] else 'FAIL'} "
              f"{results[row].get('not_in_tflm') or results[row].get('error', '')}", flush=True)
    summary = {"run": env.run_info(), "rows": results, "ok": all(v["ok"] for v in results.values())}
    (out / "export_check.json").write_text(json.dumps(summary, indent=2, default=str))
    if not summary["ok"]:
        raise SystemExit("export-check: some rows don't convert to a TFLM-runnable int8 graph")


if __name__ == "__main__":
    main()
