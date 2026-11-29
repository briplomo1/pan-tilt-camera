"""Move a Fargate task's inputs and outputs between S3 and its disk (called by pt-run, not by hand).

    python -m tools.train.tasksync pull     # PT_INPUTS {"name": "s3://..."} -> /work/input/<name>
    python -m tools.train.tasksync push     # /work/output -> PT_OUTPUT_S3

SageMaker does this itself for training jobs; Fargate has no input channels, so tasks do it here.
Transfers run in parallel threads, which matters for datasets of thousands of small files.
"""
from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import boto3

WORK = Path("/work")
WORKERS = 32


def split(uri: str) -> tuple[str, str]:
    bucket, _, key = uri.removeprefix("s3://").partition("/")
    return bucket, key


def pull() -> None:
    s3 = boto3.client("s3")
    inputs = json.loads(os.environ.get("PT_INPUTS", "{}") or "{}")
    for name, uri in inputs.items():
        bucket, prefix = split(uri)
        target = WORK / "input" / name
        keys = [o["Key"] for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix)
                for o in page.get("Contents", [])]

        def get(key: str) -> None:
            path = target / key[len(prefix):].lstrip("/")
            path.parent.mkdir(parents=True, exist_ok=True)
            s3.download_file(bucket, key, str(path))

        with ThreadPoolExecutor(WORKERS) as pool:
            list(pool.map(get, keys))
        print(f"tasksync: {name}: {len(keys)} files from {uri}")


def push() -> None:
    uri = os.environ.get("PT_OUTPUT_S3")
    source = WORK / "output"
    if not uri or not source.exists():
        print("tasksync: nothing to push")
        return
    s3 = boto3.client("s3")
    bucket, prefix = split(uri)
    files = [p for p in source.rglob("*") if p.is_file()]

    def put(path: Path) -> None:
        s3.upload_file(str(path), bucket, f"{prefix.rstrip('/')}/{path.relative_to(source).as_posix()}")

    with ThreadPoolExecutor(WORKERS) as pool:
        list(pool.map(put, files))
    print(f"tasksync: {len(files)} files to {uri}")


if __name__ == "__main__":
    {"pull": pull, "push": push}[sys.argv[1]]()
