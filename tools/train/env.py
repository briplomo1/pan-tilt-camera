"""Where a job's inputs and outputs are: SageMaker training job, Fargate task, or a local run.

    from tools.train import env
    env.preflight()                       # first line of every job: imports + GPU, or stop
    data = env.input_dir("data")          # read-only dataset
    out = env.output_dir()                # everything here ends up in S3 (or local/output/)
    ckpt = env.checkpoint_dir()           # synced to S3 during spot training; resume from it

PT_KIND=training is set by tools/aws/jobs.py (SageMaker), PT_KIND=task by tools/aws/tasks.py
(Fargate: /work, synced to S3 by tools/train/tasksync.py). Anything else is a local run and uses
local/<...> folders under the project.
"""
from __future__ import annotations

import json
import os
import tarfile
from pathlib import Path

KIND = os.environ.get("PT_KIND", "local")
ROOT = Path(__file__).resolve().parents[2]
IN_SAGEMAKER = KIND == "training"
IN_TASK = KIND == "task"
LOCAL = ROOT / "local"


def input_dir(name: str) -> Path:
    if IN_SAGEMAKER:
        path = Path("/opt/ml/input/data") / name
    elif IN_TASK:
        path = Path("/work/input") / name
    else:
        path = LOCAL / "input" / name
    # An upstream job's output arrives as model.tar.gz: unpack it once, beside a marker
    for archive in list(path.glob("*.tar.gz")) if path.exists() else []:
        target = Path("/tmp/pt-inputs") / name if (IN_SAGEMAKER or IN_TASK) else path / "unpacked"
        if not (target / ".unpacked").exists():
            target.mkdir(parents=True, exist_ok=True)
            with tarfile.open(archive) as tar:
                tar.extractall(target, filter="data")
            (target / ".unpacked").touch()
        return target
    return path


def output_dir() -> Path:
    if IN_SAGEMAKER:
        path = Path("/opt/ml/model")
    elif IN_TASK:
        path = Path("/work/output")
    else:
        path = LOCAL / "output" / os.environ.get("PT_JOB", "run")
    path.mkdir(parents=True, exist_ok=True)
    return path


def checkpoint_dir() -> Path:
    if IN_SAGEMAKER:
        path = Path("/opt/ml/checkpoints")
    elif IN_TASK:
        path = Path("/work/checkpoints")
    else:
        path = LOCAL / "checkpoints"
    path.mkdir(parents=True, exist_ok=True)
    return path


def run_info() -> dict:
    """What every artifact records about the run that made it."""
    return {
        "job": os.environ.get("PT_JOB", "local"),
        "run": os.environ.get("PT_RUN", "local"),
        "code": json.loads(os.environ.get("PT_CODE", "{}") or "{}"),
        "image": os.environ.get("PT_IMAGE_URI", os.environ.get("PT_IMAGE", "local")),
        "data_version": os.environ.get("PT_DATA_VERSION", "local"),
    }


def preflight() -> dict:
    """Check the image before doing anything costly; in SageMaker a GPU is required."""
    from tools.train.envcheck import check

    report = check(os.environ.get("PT_IMAGE", "?"), need_cuda=IN_SAGEMAKER)
    (output_dir() / "envcheck.json").write_text(json.dumps(report, indent=2))
    print(f"preflight: {report['image']} image, torch {report['versions'].get('torch')}, "
          f"cuda {report['cuda'].get('device', 'none')}")
    if not report["ok"]:
        raise SystemExit(f"preflight failed: {', '.join(report['failed'])}")
    return report
