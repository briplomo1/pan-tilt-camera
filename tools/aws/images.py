"""The two training images (infra/aws/images/): lock their dependencies, build them in AWS, record them.

    python tools/aws/images.py lock all        # requirements.in -> requirements.lock (uv, Linux wheels)
    python tools/aws/images.py build all       # CodeBuild: docker build + push to ECR, ~15-25 min each
    python tools/aws/images.py show

  tflm  Python 3.12, torch 2.10 (CUDA 12.8 wheels), litert-torch: SCRFD / YOLOv5n training, PT2E
        PTQ/QAT, .tflite export, dataset preparation
  esp   Python 3.11, torch 2.2 (CUDA 12.1 wheels), esp-ppq, ultralytics, esp-detection: ESPDet-Pico
        training, ESP-PPQ PTQ/TQT, .espdl export

An image's tag is a hash of its Dockerfile, lock file and entrypoint, so the same definition is
never built twice and every job records exactly which image it ran (infra/aws/images.json,
committed). Builds run in CodeBuild, so nothing large goes over your own connection and no local
Docker is needed.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import subprocess
import sys
import time
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.aws.common import IMAGES_RECORD, INFRA, client, now, stack_outputs  # noqa: E402

IMAGES = {
    "tflm": {"python": "3.12", "torch_index": "https://download.pytorch.org/whl/cu128", "output": "TflmRepositoryUri"},
    "esp": {"python": "3.11", "torch_index": "https://download.pytorch.org/whl/cu121", "output": "EspRepositoryUri"},
}
IMAGE_DIR = INFRA / "images"


def content_hash(name: str) -> str:
    h = hashlib.sha256()
    for path in (IMAGE_DIR / name / "Dockerfile", IMAGE_DIR / name / "requirements.lock",
                 IMAGE_DIR / "common" / "pt-run", INFRA / "buildspec.yml"):
        h.update(path.name.encode())
        h.update(path.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:12]


def lock(name: str) -> None:
    spec = IMAGES[name]
    folder = IMAGE_DIR / name
    command = [sys.executable, "-m", "uv", "pip", "compile", "--python-platform", "x86_64-manylinux_2_28",
               "--python-version", spec["python"], "--index-url", "https://pypi.org/simple",
               "--extra-index-url", spec["torch_index"], "--index-strategy", "unsafe-best-match",
               "--no-header", str(folder / "requirements.in"), "-o", str(folder / "requirements.lock")]
    print(" ".join(command))
    if subprocess.call(command):
        raise SystemExit(f"Locking {name} failed")
    print(f"{name}: {content_hash(name)}")


def source_zip() -> bytes:
    """infra/aws as CodeBuild's source: buildspec.yml at the root, images/ beside it."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(INFRA / "buildspec.yml", "buildspec.yml")
        for path in sorted(IMAGE_DIR.rglob("*")):
            if path.is_file():
                info = zipfile.ZipInfo(str(path.relative_to(INFRA)).replace("\\", "/"))
                info.external_attr = 0o755 << 16          # keep pt-run executable
                z.writestr(info, path.read_bytes().replace(b"\r\n", b"\n"))
    return buffer.getvalue()


def existing_digest(repo_uri: str, tag: str) -> str | None:
    ecr = client("ecr")
    try:
        found = ecr.describe_images(repositoryName=repo_uri.split("/", 1)[1], imageIds=[{"imageTag": tag}])
        return found["imageDetails"][0]["imageDigest"]
    except ecr.exceptions.ImageNotFoundException:
        return None


def record(name: str, entry: dict) -> None:
    data = json.loads(IMAGES_RECORD.read_text()) if IMAGES_RECORD.exists() else {}
    data[name] = entry
    IMAGES_RECORD.write_text(json.dumps(data, indent=2) + "\n")


def build(name: str, force: bool) -> None:
    outputs = stack_outputs()
    repo = outputs[IMAGES[name]["output"]]
    tag = f"{name}-{content_hash(name)}"
    digest = None if force else existing_digest(repo, tag)
    if digest:
        print(f"{name}: {repo}:{tag} already built ({digest})")
    else:
        key = f"build/{tag}.zip"
        client("s3").put_object(Bucket=outputs["BucketName"], Key=key, Body=source_zip())
        cb = client("codebuild")
        build_id = cb.start_build(
            projectName=outputs["ImageBuildProject"],
            sourceTypeOverride="S3",
            sourceLocationOverride=f"{outputs['BucketName']}/{key}",
            environmentVariablesOverride=[
                {"name": "IMAGE", "value": name, "type": "PLAINTEXT"},
                {"name": "REPO_URI", "value": repo, "type": "PLAINTEXT"},
                {"name": "TAG", "value": tag, "type": "PLAINTEXT"},
            ],
        )["build"]["id"]
        print(f"{name}: building {repo}:{tag} (CodeBuild {build_id})")
        started = time.monotonic()
        phase = None
        while True:
            b = cb.batch_get_builds(ids=[build_id])["builds"][0]
            if b["currentPhase"] != phase:
                phase = b["currentPhase"]
                print(f"  {time.monotonic() - started:6.0f} s  {phase}")
            if b["buildStatus"] != "IN_PROGRESS":
                break
            time.sleep(15)
        if b["buildStatus"] != "SUCCEEDED":
            logs = b.get("logs", {}).get("deepLink", "")
            raise SystemExit(f"{name}: build {b['buildStatus']} - logs: {logs}")
        digest = existing_digest(repo, tag)
    record(name, {"uri": f"{repo}@{digest}", "repository": repo, "tag": tag, "digest": digest,
                  "python": IMAGES[name]["python"], "recorded": now()})
    print(f"{name}: {repo}@{digest}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["lock", "build", "show"])
    parser.add_argument("image", nargs="?", default="all", choices=["all", *IMAGES])
    parser.add_argument("--force", action="store_true", help="rebuild even if this tag exists")
    args = parser.parse_args()
    names = list(IMAGES) if args.image == "all" else [args.image]
    if args.command == "lock":
        for n in names:
            lock(n)
    elif args.command == "build":
        for n in names:
            build(n, args.force)
    else:
        for n in names:
            print(f"{n}: definition {content_hash(n)}")
        if IMAGES_RECORD.exists():
            print(IMAGES_RECORD.read_text())


if __name__ == "__main__":
    main()
