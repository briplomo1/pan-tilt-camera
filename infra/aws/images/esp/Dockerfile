# pan-tilt/train-esp: ESPDet-Pico training (Espressif esp-detection) and ESP-PPQ PTQ / TQT to .espdl.
# Built by tools/aws/images.py (CodeBuild); build context is infra/aws/images.
# Python 3.11: esp-ppq needs >= 3.11, esp-detection's numpy 1.24.4 needs <= 3.11.
FROM public.ecr.aws/docker/library/python:3.11-slim-bookworm

ARG ESP_DETECTION_COMMIT=28de5902a357d99dd9a5db0f52905255641c5a78
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 PT_IMAGE=esp \
    ESP_DETECTION_DIR=/opt/esp-detection
# libgl1: ultralytics pulls the non-headless opencv-python
RUN apt-get update \
 && apt-get install -y --no-install-recommends git ca-certificates libgl1 libglib2.0-0 \
 && rm -rf /var/lib/apt/lists/*

COPY esp/requirements.lock /tmp/requirements.lock
RUN pip install uv==0.13.10 \
 && uv pip install --system --index-strategy unsafe-best-match \
        --extra-index-url https://download.pytorch.org/whl/cu121 -r /tmp/requirements.lock

# esp-detection is a repo of scripts, not a package: clone it at the pinned commit
RUN git clone https://github.com/espressif/esp-detection.git "$ESP_DETECTION_DIR" \
 && git -C "$ESP_DETECTION_DIR" checkout "$ESP_DETECTION_COMMIT" \
 && python -c "import torch, esp_ppq, ultralytics; print('torch', torch.__version__)"

COPY common/pt-run /usr/local/bin/pt-run
RUN chmod +x /usr/local/bin/pt-run
WORKDIR /opt/code
ENTRYPOINT ["pt-run"]
