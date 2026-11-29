"""Row packages (tools/models/manifest.py) and the packs deploy.py builds from them.

    python -m unittest discover -s tools/tests -t .
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.models.manifest import MANIFEST_FORMAT, MANIFEST_NAME, load_row  # noqa: E402
from tools.models.pack_models import build_pack, read_pack  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


class StockRowsTest(unittest.TestCase):
    def test_b0_device_manifest(self):
        row = load_row(ROOT / "models" / "B0")
        text = row.device_text()
        lines = dict(line.split("=", 1) for line in text.splitlines())
        self.assertEqual(lines["row"], "B0")
        self.assertEqual(lines["head"], "msrmnp")
        # Stage order kept, stored by stem as in the pack
        self.assertEqual(lines["files"], "human_face_detect_msr_s8_v1,human_face_detect_mnp_s8_v1")
        self.assertEqual(lines["input"], "160x120")

    def test_pack_holds_files_and_manifest_only(self):
        for name in ("B0", "P-stock"):
            row = load_row(ROOT / "models" / name)
            entries = read_pack(build_pack(row.pack_files()))
            self.assertTrue(all(e["crc_ok"] for e in entries))
            self.assertTrue(all(e["offset"] % 16 == 0 for e in entries))   # ESP-DL uses weights in place
            self.assertEqual([e["name"] for e in entries][-1], MANIFEST_NAME)
            self.assertEqual(entries[-1]["format"], MANIFEST_FORMAT)
            self.assertEqual(len(entries), len(row.files) + 1)


class ValidationTest(unittest.TestCase):
    def make(self, folder: Path, **overrides) -> Path:
        folder.mkdir(parents=True)
        (folder / "m.tflite").write_bytes(b"\0" * 32)
        manifest = {"row": folder.name, "backend": "tflite-micro", "head": "scrfd", "files": ["m.tflite"],
                    "input": [224, 160], "quantization": "T1 per-channel"}
        manifest.update(overrides)
        (folder / "manifest.json").write_text(json.dumps(manifest))
        return folder

    def test_valid(self):
        with tempfile.TemporaryDirectory() as tmp:
            row = load_row(self.make(Path(tmp) / "S-PC"))
            self.assertEqual(row.input, (224, 160))

    def test_rejects(self):
        cases = {
            "folder": {"row": "S-QC"},
            "head": {"head": "msrmnp"},
            "stride": {"input": [320, 240]},          # 240 isn't a multiple of 32
            "format": {"backend": "esp-dl", "head": "espdet"},
            "quant": {"quantization": "x" * 40},
        }
        for name, overrides in cases.items():
            with self.subTest(name), tempfile.TemporaryDirectory() as tmp:
                with self.assertRaises(SystemExit):
                    load_row(self.make(Path(tmp) / "S-PC", **overrides))


if __name__ == "__main__":
    unittest.main()
