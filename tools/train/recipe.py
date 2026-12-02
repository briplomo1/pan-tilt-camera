"""Row recipes (docs/EXPERIMENT_PLAN.md §0.2.1 rule 1): infra/aws/rows/base.yaml, then the row's model
block, then infra/aws/rows/<row>.yaml.

    from tools.train import recipe
    r = recipe.load("S-QC")          # r["model"], r["method"], r["weights"], r["qat"]["lr"], ...
    recipe.save(r, out_dir)          # recipe.json beside the results: what this run actually used

A row file may only set the keys in ROW_KEYS, so the rows of one model can differ in nothing but
how they are quantized (tests/test_recipe.py checks every row).
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
ROWS = ROOT / "infra" / "aws" / "rows"
ROW_KEYS = {"model", "method", "weights"}
METHODS = {"float", "ptq", "qat", "espdl_ptq", "espdl_tqt"}
MODELS = {"scrfd", "yolov5n", "espdet_pico"}


def rows() -> list[str]:
    return sorted(p.stem for p in ROWS.glob("*.yaml") if p.stem != "base")


def load(row: str) -> dict:
    base = yaml.safe_load((ROWS / "base.yaml").read_text(encoding="utf-8"))
    spec = yaml.safe_load((ROWS / f"{row}.yaml").read_text(encoding="utf-8")) or {}
    extra = set(spec) - ROW_KEYS
    if extra:
        raise ValueError(f"{row}: a row may only set {sorted(ROW_KEYS)}, not {sorted(extra)} (put shared settings in base.yaml)")
    if spec.get("model") not in MODELS or spec.get("method") not in METHODS:
        raise ValueError(f"{row}: model must be one of {sorted(MODELS)}, method one of {sorted(METHODS)}")
    if spec["method"] != "float" and spec.get("weights") not in ("per_channel", "per_tensor"):
        raise ValueError(f"{row}: a quantized row needs weights: per_channel | per_tensor")
    resolved = copy.deepcopy(base)
    resolved["model_settings"] = resolved.pop("models")[spec["model"]]
    resolved.update(spec)
    resolved["row"] = row
    resolved["float_row"] = float_row(row, spec["model"])
    return resolved


def float_row(row: str, model: str) -> str:
    """The F row every quantized row of this model starts from."""
    return {"scrfd": "S-F", "yolov5n": "Y-F", "espdet_pico": "P-F"}[model]


def save(resolved: dict, out: Path) -> Path:
    path = Path(out) / "recipe.json"
    path.write_text(json.dumps(resolved, indent=2))
    return path
