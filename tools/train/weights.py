"""Pretrained weights: downloaded once, checked against a pinned SHA-256, cached.

    from tools.train.weights import fetch
    path = fetch(url, sha256, "scrfd_500m_bnkps.pth")

The cache is build/weights/ locally and /tmp/pt-weights in a job (SageMaker and Fargate have
internet access). A file whose hash differs from the pinned one is an error, never used.
"""
from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

from tools.train import env


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch(url: str, digest: str, name: str, cache: str | Path | None = None) -> Path:
    folder = Path(cache) if cache else (env.ROOT / "build" / "weights" if env.KIND == "local" else Path("/tmp/pt-weights"))
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    if not path.exists() or sha256(path) != digest:
        tmp = path.with_suffix(path.suffix + ".part")
        urllib.request.urlretrieve(url, tmp)
        got = sha256(tmp)
        if got != digest:
            tmp.unlink()
            raise ValueError(f"{name}: SHA-256 {got} from {url}, expected {digest}")
        tmp.replace(path)
    return path
