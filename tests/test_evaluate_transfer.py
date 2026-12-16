import csv
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from gst.evaluate_transfer import evaluate_rows, write_review_sheet


class FixedPipeline:
    def transfer(self, text):
        if text.startswith("kind"):
            return SimpleNamespace(text=text, status="passed_through", reason=None)
        if text.startswith("rewrite"):
            return SimpleNamespace(text="kind rewrite", status="rewritten", reason=None)
        return SimpleNamespace(text=text, status="no_rewrite", reason="rejected")


class TransferEvaluationTests(unittest.TestCase):
    def test_reports_gate_and_full_pipeline_outcomes(self):
        report, records = evaluate_rows(
            [
                (4, {"Toxicity": "0", "tweet": "kind original"}),
                (5, {"Toxicity": "1", "tweet": "rewrite this"}),
                (6, {"Toxicity": "1", "tweet": "abstain here"}),
                (7, {"Toxicity": "1", "tweet": "kind mislabeled"}),
            ],
            FixedPipeline(),
        )
        self.assertEqual(report["examples"], 4)
        self.assertEqual(report["gate_accuracy"], 0.75)
        self.assertEqual(report["kind_passthrough_rate"], 1.0)
        self.assertEqual(report["unkind_rewrite_rate"], 1 / 3)
        self.assertEqual(report["unkind_abstention_rate"], 1 / 3)
        self.assertEqual(report["unkind_gate_passthrough_rate"], 1 / 3)
        self.assertEqual(records[0]["row_index"], 4)
        self.assertEqual(report["gate_confusion"]["1"]["0"], 1)

    def test_review_sheet_is_shuffled_without_status_or_scores(self):
        records = [
            {
                "row_index": 1, "original": "first", "output": "first rewrite",
                "status": "rewritten", "reason": None,
            },
            {
                "row_index": 2, "original": "second", "output": "second rewrite",
                "status": "no_rewrite", "reason": "failed",
            },
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ratings.csv"
            mapping = write_review_sheet(records, path, seed=3)
            with path.open(newline="", encoding="utf-8") as source:
                rows = list(csv.DictReader(source))
            self.assertEqual(set(mapping.values()), {1, 2})
            self.assertNotEqual(
                [row["original"] for row in rows], ["first", "second"]
            )
            self.assertNotIn("status", rows[0])
            self.assertEqual(rows[0]["kindness_1_to_5"], "")
            with self.assertRaises(FileExistsError):
                write_review_sheet(records, path, seed=3)

    def test_rejects_nonbinary_labels(self):
        with self.assertRaisesRegex(ValueError, "Toxicity labels"):
            evaluate_rows([{"Toxicity": 1.5, "tweet": "bad"}], FixedPipeline())


if __name__ == "__main__":
    unittest.main()
