"""Row recipes (tools/train/recipe.py, infra/aws/rows/): every row resolves, and the rows of one model
differ only in their method keys (docs/EXPERIMENT_PLAN.md §0.2.1 rule 1).

    python -m unittest tools.tests.test_recipe
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.train import recipe  # noqa: E402


class RecipeTest(unittest.TestCase):
    def test_every_row_resolves(self):
        names = recipe.rows()
        self.assertIn("S-QC", names)
        for row in names:
            r = recipe.load(row)
            self.assertEqual(r["row"], row)
            self.assertEqual(r["seed"], 2026)

    def test_rows_of_a_model_differ_only_in_method_keys(self):
        by_model: dict[str, list[dict]] = {}
        for row in recipe.rows():
            r = recipe.load(row)
            by_model.setdefault(r["model"], []).append(r)
        for model, resolved in by_model.items():
            reference = {k: v for k, v in resolved[0].items() if k not in recipe.ROW_KEYS | {"row"}}
            for r in resolved[1:]:
                rest = {k: v for k, v in r.items() if k not in recipe.ROW_KEYS | {"row"}}
                self.assertEqual(rest, reference, f"{r['row']} differs from {resolved[0]['row']} beyond its method")

    def test_every_model_shares_input_and_evaluation(self):
        resolved = [recipe.load(row) for row in recipe.rows()]
        self.assertEqual(len({tuple(r["input_wh"]) for r in resolved}), 1)
        self.assertEqual(len({str(r["eval"]) for r in resolved}), 1)
        self.assertEqual(len({r["data"] for r in resolved}), 1)

    def test_row_cannot_override_shared_settings(self):
        bad = recipe.ROWS / "ZZ-test.yaml"
        bad.write_text("model: scrfd\nmethod: ptq\nweights: per_channel\nseed: 1\n")
        try:
            with self.assertRaises(ValueError):
                recipe.load("ZZ-test")
        finally:
            bad.unlink()


if __name__ == "__main__":
    unittest.main()
