"""Row packages: models/<row>/manifest.json plus the row's model files (docs/EXPERIMENT_PLAN.md §0.4).

    row = load_row(Path("models/B0"))
    files = row.pack_files()          # model files + the device manifest, ready for build_pack()

The JSON is the source of truth. The device gets a key=value copy (src/models/Manifest.h) with
files named by their stem, which is how they are stored in the pack.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

from tools.models.pack_models import PackedFile

BACKENDS = {"esp-dl": {"msrmnp": 2, "espdet": 1}, "tflite-micro": {"scrfd": 1, "yolov5": 1}}
FORMATS = {"esp-dl": "espdl", "tflite-micro": "tflite"}
MANIFEST_NAME = "manifest"      # pack entry the firmware looks for
MANIFEST_FORMAT = "rowinfo"
QUANT_MAX = 31                  # ModelInfoMsg.quantization is char[32]
NAME_MAX = 31                   # pack Entry.name is char[32]


@dataclass
class Row:
    folder: Path
    row: str
    backend: str
    head: str
    files: list[Path]
    input: tuple[int, int]
    score_threshold: float
    nms_iou: float
    max_detections: int
    quantization: str
    arena_bytes: int
    source: dict = field(default_factory=dict)
    head_params: dict = field(default_factory=dict)     # yolov5: {"anchors": 3 x 3 x [w, h] input pixels}

    def device_text(self) -> str:
        lines = {
            "row": self.row,
            "backend": self.backend,
            "head": self.head,
            "files": ",".join(f.stem for f in self.files),
            "input": f"{self.input[0]}x{self.input[1]}",
            "score_threshold": f"{self.score_threshold:g}",
            "nms_iou": f"{self.nms_iou:g}",
            "max_detections": str(self.max_detections),
            "quantization": self.quantization,
            "arena_bytes": str(self.arena_bytes),
        }
        if "anchors" in self.head_params:
            lines["anchors"] = ",".join(f"{v:g}" for v in flat(self.head_params["anchors"]))
        return "".join(f"{k}={v}\n" for k, v in lines.items())

    def pack_files(self) -> list[PackedFile]:
        files = [PackedFile(f.stem, f.suffix.lstrip("."), f.read_bytes()) for f in self.files]
        files.append(PackedFile(MANIFEST_NAME, MANIFEST_FORMAT, self.device_text().encode("utf-8")))
        return files

    def file_hashes(self) -> dict[str, str]:
        return {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in self.files}


def load_row(folder: Path) -> Row:
    """Read and check models/<row>/manifest.json; SystemExit with every problem found."""
    path = folder / "manifest.json"
    if not path.exists():
        raise SystemExit(f"{path} not found")
    m = json.loads(path.read_text(encoding="utf-8"))
    problems: list[str] = []

    def need(key: str, kind):
        if key not in m:
            problems.append(f"missing '{key}'")
            return None
        if not isinstance(m[key], kind):
            problems.append(f"'{key}' should be {kind}")
            return None
        return m[key]

    row = need("row", str)
    backend = need("backend", str)
    head = need("head", str)
    names = need("files", list) or []
    size = need("input", list) or []
    quant = need("quantization", str) or ""

    if row and row != folder.name:
        problems.append(f"row '{row}' doesn't match its folder '{folder.name}'")
    heads = BACKENDS.get(backend or "")
    if heads is None:
        problems.append(f"backend must be one of {sorted(BACKENDS)}")
    elif head not in heads:
        problems.append(f"head for {backend} must be one of {sorted(heads)}")
    elif len(names) != heads[head]:
        problems.append(f"head '{head}' takes {heads[head]} file(s), got {len(names)}")

    files = [folder / n for n in names]
    for f in files:
        if not f.exists():
            problems.append(f"file {f} not found")
        elif backend in FORMATS and f.suffix.lstrip(".") != FORMATS[backend]:
            problems.append(f"{f.name}: {backend} takes .{FORMATS[backend]} files")
        if len(f.stem.encode()) > NAME_MAX:
            problems.append(f"{f.name}: stem longer than {NAME_MAX} bytes")
    if len({f.stem for f in files}) != len(files):
        problems.append("file stems must be unique")
    if len(size) != 2 or not all(isinstance(v, int) and v > 0 for v in size):
        problems.append("input must be [width, height]")
    elif backend == "tflite-micro" and any(v % 32 for v in size):
        problems.append("tflite-micro inputs must be multiples of 32 (stride-32 heads)")
    head_params = m.get("head_params", {})
    if head == "yolov5" and len(flat(head_params.get("anchors", []))) != 18:
        problems.append("yolov5 rows need head_params.anchors: 3 strides x 3 anchors x [w, h]")
    if len(quant.encode()) > QUANT_MAX:
        problems.append(f"quantization text longer than {QUANT_MAX} bytes")

    if problems:
        raise SystemExit(f"{path}:\n  " + "\n  ".join(problems))
    return Row(
        folder=folder, row=row, backend=backend, head=head, files=files, input=(size[0], size[1]),
        score_threshold=float(m.get("score_threshold", 0.5)), nms_iou=float(m.get("nms_iou", 0.5)),
        max_detections=int(m.get("max_detections", 20)), quantization=quant,
        arena_bytes=int(m.get("arena_bytes", 0)), source=m.get("source", {}), head_params=head_params,
    )


def flat(values) -> list[float]:
    if isinstance(values, (list, tuple)):
        return [v for x in values for v in flat(x)]
    return [float(values)]
