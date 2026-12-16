import csv
import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


HAS_DEPENDENCIES = (
    importlib.util.find_spec("numpy") is not None
    and importlib.util.find_spec("pymc") is not None
)
if HAS_DEPENDENCIES:
    import numpy as np

    from classifiers.bayesian_nb_kind_class import BayesianNaiveBayesKindClassifier
    from classifiers.nb_kind_class import NaiveBayesKindClassifier
    from gst.classifier_artifacts import (
        _load_gate,
        _save_gate,
        classify_original,
        load_classifiers,
        load_parallel_messages,
        train_classifiers,
    )
    from train_split import split_tweets_three_way


@unittest.skipUnless(HAS_DEPENDENCIES, "numpy and pymc are required")
class ClassifierArtifactTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.data = self.root / "tweets.csv"
        self.output = self.root / "models"
        with self.data.open("w", encoding="utf-8", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=["Toxicity", "tweet"])
            writer.writeheader()
            for label in (0, 1):
                for index in range(10):
                    writer.writerow({
                        "Toxicity": label,
                        "tweet": f"class{label} token{label}x{index}",
                    })
        self.parallel = self.root / "paradetox.tsv"
        with self.parallel.open("w", encoding="utf-8", newline="") as output:
            writer = csv.DictWriter(
                output, fieldnames=["toxic", "neutral1", "neutral2", "neutral3"],
                delimiter="\t",
            )
            writer.writeheader()
            writer.writerows([
                {"toxic": "parallel toxic unique", "neutral1": "parallel kind unique",
                 "neutral2": "alternate kind unique", "neutral3": ""},
                {"toxic": "second toxic unique", "neutral1": "",
                 "neutral2": "second kind unique", "neutral3": ""},
            ])

    def test_parallel_loader_flattens_each_nonempty_message_with_expected_label(self):
        texts, labels, provenance = load_parallel_messages(self.parallel)

        self.assertEqual(texts, [
            "parallel toxic unique", "parallel kind unique", "alternate kind unique",
            "second toxic unique", "second kind unique",
        ])
        self.assertEqual(labels, [1, 0, 0, 1, 0])
        self.assertEqual(provenance["source_rows"], 2)
        self.assertEqual(provenance["messages"], {
            "kind": 3, "unkind": 2, "total": 5,
        })
        self.assertEqual(provenance["label_mapping"], {"toxic": 1, "neutral": 0})
        self.assertIsNone(provenance["upstream_revision"])

    def test_parallel_loader_rejects_malformed_rows(self):
        malformed = self.root / "malformed.tsv"
        malformed.write_text("toxic\tneutral1\tneutral2\tneutral3\nbad\tgood\n",
                             encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "exactly four TSV fields"):
            load_parallel_messages(malformed)

    def test_round_trip_uses_only_training_rows_and_preserves_predictions(self):
        splits = split_tweets_three_way(self.data, rand=7)
        texts = [row["tweet"] for row in splits.train]
        labels = [int(row["Toxicity"]) for row in splits.train]
        parallel_texts, parallel_labels, parallel_provenance = load_parallel_messages(
            self.parallel
        )
        texts.extend(parallel_texts)
        labels.extend(parallel_labels)
        originals = ["class0 token0x1", "class1 token1x1", "unseen"]
        expected_gate = BayesianNaiveBayesKindClassifier(
            n_samples=3, random_seed=11
        ).fit(texts, labels)
        expected_deletion = NaiveBayesKindClassifier().fit(texts, labels)

        metadata = train_classifiers(
            self.data, self.output, split_seed=7, model_seed=11, draws=3,
            parallel_data_path=self.parallel,
        )
        gate, deletion = load_classifiers(self.output)
        self.assertEqual(metadata["split"], splits.provenance)
        self.assertEqual(metadata["training_data"]["paradetox"], parallel_provenance)
        self.assertEqual(
            metadata["training_data"]["combined_examples"],
            len(splits.train) + len(parallel_texts),
        )
        self.assertIn("parallel", gate._vocabulary)
        self.assertEqual(metadata["gate"]["random_seed"], 11)
        self.assertEqual(metadata["gate"]["n_samples"], 3)
        np.testing.assert_array_equal(
            gate.predict_proba(originals), expected_gate.predict_proba(originals)
        )
        self.assertEqual(deletion.predict_proba(originals), expected_deletion.predict_proba(originals))
        for row in splits.validation + splits.test:
            unique_token = row["tweet"].split()[1]
            self.assertNotIn(unique_token, gate._vocabulary)
            self.assertNotIn(unique_token, deletion._vocabulary)
        self.assertEqual(json.loads((self.output / "metadata.json").read_text()), metadata)
        with self.assertRaises(FileExistsError):
            train_classifiers(
                self.data, self.output, draws=3, parallel_data_path=self.parallel
            )

    def test_single_draw_and_empty_vocabulary_round_trip(self):
        for index, texts in enumerate((["good", "bad"], ["!", "?"])):
            with self.subTest(texts=texts):
                gate = BayesianNaiveBayesKindClassifier(n_samples=1, random_seed=5)
                gate.fit(texts, [0, 1])
                path = self.root / f"gate-{index}.npz"
                _save_gate(gate, path)
                restored = _load_gate(path, {
                    "alpha": 1.0, "class_alpha": 1.0, "n_samples": 1, "random_seed": 5,
                })
                np.testing.assert_array_equal(
                    restored.predict_proba(["good"]), gate.predict_proba(["good"])
                )

    def test_original_gate_decision_tie_and_errors(self):
        gate = BayesianNaiveBayesKindClassifier(n_samples=1, random_seed=5)
        with patch.object(gate, "predict_proba", return_value=[(0.5, 0.5)]) as predict:
            self.assertEqual(classify_original(gate, " Original Tweet "), 0)
            predict.assert_called_once_with([" Original Tweet "])
        with patch.object(gate, "predict", return_value=[1]):
            self.assertEqual(classify_original(gate, "bad"), 1)
        for predictions in ([], [0, 1], [True], [2]):
            with self.subTest(predictions=predictions), \
                    patch.object(gate, "predict", return_value=predictions), \
                    self.assertRaises(ValueError):
                classify_original(gate, "bad")
        with patch.object(gate, "predict", side_effect=RuntimeError("classifier failed")), \
                self.assertRaisesRegex(RuntimeError, "classifier failed"):
            classify_original(gate, "bad")
        with self.assertRaises(ValueError):
            classify_original(gate, " ")

    def test_detects_mismatched_artifacts(self):
        train_classifiers(
            self.data, self.output, draws=2, parallel_data_path=self.parallel
        )
        with (self.output / "deletion.json").open("a", encoding="utf-8") as output:
            output.write(" ")
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            load_classifiers(self.output)

    def test_cli_writes_loadable_artifacts(self):
        subprocess.run(
            [sys.executable, "-m", "gst.classifier_artifacts", "--data", str(self.data),
             "--output-dir", str(self.output), "--draws", "1",
             "--parallel-data", str(self.parallel)],
            check=True, capture_output=True, text=True,
        )
        gate, deletion = load_classifiers(self.output)
        self.assertIn(classify_original(gate, "class0"), (0, 1))
        self.assertEqual(len(deletion.predict_proba(["class1"])), 1)


if __name__ == "__main__":
    unittest.main()
