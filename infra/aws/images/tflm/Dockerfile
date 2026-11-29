# pan-tilt/train-tflm: SCRFD / YOLOv5n training, PT2E PTQ and QAT, int8 .tflite export, data prep.
# Built by tools/aws/images.py (CodeBuild); build context is infra/aws/images.
# No CUDA in the base: torch's wheels bring their CUDA 12.8 libraries; SageMaker GPU hosts bring the driver.
FROM public.ecr.aws/docker/library/python:3.12-slim-bookworm

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 PT_IMAGE=tflm
RUN apt-get update \
 && apt-get install -y --no-install-recommends git ca-certificates libglib2.0-0 \
 && rm -rf /var/lib/apt/lists/*

COPY tflm/requirements.lock /tmp/requirements.lock
RUN pip install uv==0.13.10 \
 && uv pip install --system --index-strategy unsafe-best-match \
        --extra-index-url https://download.pytorch.org/whl/cu128 -r /tmp/requirements.lock \
 && python -c "import torch, litert_torch, ai_edge_litert, onnx, cv2; print('torch', torch.__version__)"

COPY common/pt-run /usr/local/bin/pt-run
RUN chmod +x /usr/local/bin/pt-run
WORKDIR /opt/code
ENTRYPOINT ["pt-run"]
