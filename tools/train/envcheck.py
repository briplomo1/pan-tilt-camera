"""Is everything in the image importable, and does the GPU work?

Every job calls this through env.preflight() before doing anything else. After an image build,
run it on its own as a Fargate task (CPU, so CUDA isn't required there):

    python tools/aws/tasks.py run envcheck-tflm --wait
    python tools/aws/tasks.py run envcheck-esp --wait
"""
from __future__ import annotations

import importlib
import json
import os
import platform
import sys
import time
from importlib import metadata

REQUIRED = {
    "tflm": ["torch", "torchvision", "litert_torch", "ai_edge_litert", "ai_edge_quantizer", "torchao", "onnx",
             "onnxruntime", "onnx2torch", "cv2", "numpy", "scipy", "yaml"],
    "esp": ["torch", "torchvision", "esp_ppq", "ultralytics", "onnx", "onnxsim", "onnxruntime", "cv2", "numpy",
            "yaml"],
}
DISTRIBUTIONS = ["torch", "torchvision", "litert-torch", "ai-edge-litert", "ai-edge-quantizer", "torchao", "onnx",
                 "onnxruntime", "onnxsim", "onnx2torch", "esp-ppq", "ultralytics", "numpy", "opencv-python",
                 "opencv-python-headless"]


def check(image: str, need_cuda: bool) -> dict:
    report: dict = {"image": image, "python": sys.version.split()[0], "platform": platform.platform(),
                    "versions": {}, "imports": {}, "cuda": {}, "failed": []}
    for dist in DISTRIBUTIONS:
        try:
            report["versions"][dist] = metadata.version(dist)
        except metadata.PackageNotFoundError:
            pass

    for module in REQUIRED.get(image, []):
        try:
            importlib.import_module(module)
            report["imports"][module] = "ok"
        except Exception as e:
            report["imports"][module] = f"{type(e).__name__}: {e}"
            report["failed"].append(module)

    import torch

    cuda = torch.cuda.is_available()
    report["cuda"] = {"available": cuda, "torch_cuda": torch.version.cuda}
    if cuda:
        report["cuda"]["device"] = torch.cuda.get_device_name(0)
        a = torch.randn(4096, 4096, device="cuda")
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(10):
            a = a @ a / 64
        torch.cuda.synchronize()
        report["cuda"]["matmul_tflops"] = round(10 * 2 * 4096 ** 3 / (time.perf_counter() - start) / 1e12, 1)
    elif need_cuda:
        report["failed"].append("cuda")

    if image == "esp":
        detection = os.environ.get("ESP_DETECTION_DIR", "")
        present = os.path.isfile(os.path.join(detection, "espdet_run.py"))
        report["esp_detection"] = {"dir": detection, "present": present}
        if not present:
            report["failed"].append("esp-detection")

    report["ok"] = not report["failed"]
    return report


def main() -> None:
    report = check(os.environ.get("PT_IMAGE", "?"), need_cuda=os.environ.get("PT_KIND") == "training")
    print(json.dumps(report, indent=2))
    if not report["ok"]:
        raise SystemExit(f"envcheck failed: {', '.join(report['failed'])}")


if __name__ == "__main__":
    main()
