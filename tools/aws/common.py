"""Shared AWS plumbing for tools/aws/: settings, session, stack outputs, records.

Settings live in infra/aws/settings.json (region, profile, stack name). Credentials come from the
AWS CLI's normal chain: run `aws login` (or `aws sso login --profile ...`) first.
"""
from __future__ import annotations

import json
import time
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
INFRA = ROOT / "infra" / "aws"
SETTINGS = INFRA / "settings.json"
IMAGES_RECORD = INFRA / "images.json"        # committed: which image digests the jobs use
JOBS_RECORD = ROOT / "results" / "aws" / "jobs.jsonl"


def settings() -> dict:
    return json.loads(SETTINGS.read_text())


@lru_cache(maxsize=1)
def session():
    import boto3

    s = settings()
    try:
        sess = boto3.Session(profile_name=s.get("profile"), region_name=s["region"])
        sess.client("sts").get_caller_identity()
        return sess
    except Exception as e:
        raise SystemExit(f"AWS credentials don't work ({e.__class__.__name__}: {e}).\n"
                         "Log in first: aws login   (or: aws sso login --profile <profile>)")


def client(name: str):
    return session().client(name)


def account_id() -> str:
    return client("sts").get_caller_identity()["Account"]


@lru_cache(maxsize=1)
def stack_outputs() -> dict[str, str]:
    name = settings()["stack"]
    try:
        stack = client("cloudformation").describe_stacks(StackName=name)["Stacks"][0]
    except Exception:
        raise SystemExit(f"Stack '{name}' not found: python tools/aws/infra.py deploy")
    return {o["OutputKey"]: o["OutputValue"] for o in stack.get("Outputs", [])}


def bucket() -> str:
    return stack_outputs()["BucketName"]


def s3_uri(key: str) -> str:
    return f"s3://{bucket()}/{key.lstrip('/')}"


def images() -> dict:
    if not IMAGES_RECORD.exists():
        raise SystemExit("No images built yet: python tools/aws/images.py build all")
    return json.loads(IMAGES_RECORD.read_text())


def append_record(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")
