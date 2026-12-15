import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from train_split import split_tweets, split_tweets_three_way


class SplitTweetsTests(unittest.TestCase):
    def test_stratified_fraction_and_seeded_reproducibility(self):
        rows = [
            {"Toxicity": str(label), "tweet": f"tweet {label}-{index}"}
            for label, count in ((0, 5), (1, 3))
            for index in range(count)
        ]
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "tweets.csv"
            with path.open("w", encoding="utf-8", newline="") as csv_file:
                writer = csv.DictWriter(csv_file, fieldnames=("Toxicity", "tweet"))
                writer.writeheader()
                writer.writerows(rows)

            first = split_tweets(path, rand=7, train_fraction=0.6)
            second = split_tweets(path, rand=7, train_fraction=0.6)

        self.assertEqual(first, second)
        train, test = first
        self.assertEqual(
            {label: sum(row["Toxicity"] == label for row in train) for label in ("0", "1")},
            {"0": 3, "1": 1},
        )
        self.assertEqual(
            {label: sum(row["Toxicity"] == label for row in test) for label in ("0", "1")},
            {"0": 2, "1": 2},
        )

    def test_rejects_invalid_fraction(self):
        for fraction in (0, 1, -0.1, float("nan"), True):
            with self.subTest(fraction=fraction), self.assertRaises(ValueError):
                split_tweets("missing.csv", train_fraction=fraction)
class TrainSplitTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "tweets.csv"

    def write_rows(self, rows):
        with self.path.open("w", encoding="utf-8", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=["idx", "Toxicity", "tweet"])
            writer.writeheader()
            writer.writerows(rows)

    @staticmethod
    def rows(count=10):
        return [
            {"idx": f"{label}-{index}", "Toxicity": str(label),
             "tweet": f"class {label} tweet {index}"}
            for label in (0, 1) for index in range(count)
        ]

    def test_three_way_groups_duplicates_and_records_provenance(self):
        rows = self.rows()
        rows.extend([
            {"idx": "duplicate-0", "Toxicity": "0", "tweet": "  CLASS  0 tweet 0  "},
            {"idx": "duplicate-1", "Toxicity": "1", "tweet": "class 1 tweet 0"},
        ])
        self.write_rows(rows)
        manifest_path = Path(self.directory.name) / "split.json"
        result = split_tweets_three_way(self.path, rand=7, manifest_path=manifest_path)
        self.assertEqual(result, split_tweets_three_way(self.path, rand=7))

        seen = {}
        for name in ("train", "validation", "test"):
            partition = getattr(result, name)
            self.assertEqual({row["Toxicity"] for row in partition}, {"0", "1"})
            for row in partition:
                key = " ".join(row["tweet"].split()).casefold()
                self.assertEqual(seen.setdefault(key, name), name)
        self.assertEqual(sum(len(getattr(result, name)) for name in (
            "train", "validation", "test"
        )), len(rows))
        provenance = result.provenance
        self.assertEqual(json.loads(manifest_path.read_text()), provenance)
        self.assertEqual(provenance["source_sha256"], hashlib.sha256(self.path.read_bytes()).hexdigest())
        indices = provenance["row_indices"]
        self.assertEqual(sorted(sum(indices.values(), [])), list(range(len(rows))))
        for name in ("train", "validation", "test"):
            self.assertEqual([rows[index]["idx"] for index in indices[name]],
                             [row["idx"] for row in getattr(result, name)])
        with self.assertRaises(FileExistsError):
            split_tweets_three_way(self.path, rand=7, manifest_path=manifest_path)

    def test_two_way_honors_fraction_and_retains_return_shape(self):
        self.write_rows(self.rows(20))
        train, test = split_tweets(self.path, rand=3, train_fraction=0.25)
        self.assertEqual((len(train), len(test)), (10, 30))
        self.assertEqual(split_tweets(self.path, rand=3, train_fraction=0.25), (train, test))
        self.assertEqual({row["Toxicity"] for row in train}, {"0", "1"})

    def test_three_way_honors_fractions_for_unique_tweets(self):
        self.write_rows(self.rows(20))
        splits = split_tweets_three_way(
            self.path, rand=3, train_fraction=0.5, validation_fraction=0.2
        )
        self.assertEqual(tuple(map(len, splits[:3])), (20, 8, 12))
        for label in ("0", "1"):
            self.assertEqual(splits.provenance["class_counts"][label],
                             {"train": 10, "validation": 4, "test": 6})
        other_seed = split_tweets_three_way(
            self.path, rand=4, train_fraction=0.5, validation_fraction=0.2
        )
        self.assertNotEqual(splits.provenance["row_indices"], other_seed.provenance["row_indices"])

    def test_splits_preserve_conflicting_duplicate_labels(self):
        rows = self.rows()
        rows.append({"idx": "conflict", "Toxicity": "1", "tweet": "CLASS 0 TWEET 0"})
        self.write_rows(rows)

        train, test = split_tweets(self.path)
        self.assertEqual(len(train) + len(test), len(rows))
        conflict_labels = {
            row["Toxicity"]
            for row in train + test
            if " ".join(row["tweet"].split()).casefold() == "class 0 tweet 0"
        }
        self.assertEqual(conflict_labels, {"0", "1"})
        self.assertEqual({row["Toxicity"] for row in train}, {"0", "1"})
        self.assertEqual({row["Toxicity"] for row in test}, {"0", "1"})

        splits = split_tweets_three_way(self.path)
        self.assertEqual(
            sum(len(getattr(splits, name)) for name in ("train", "validation", "test")),
            len(rows),
        )
        self.assertEqual(
            splits.provenance["duplicate_key"],
            "casefolded whitespace-normalized tweet and Toxicity",
        )

    def test_three_way_rejects_insufficient_class_groups(self):
        self.write_rows(self.rows(2))
        with self.assertRaisesRegex(ValueError, "each class"):
            split_tweets_three_way(self.path)

    def test_invalid_fractions_and_rows_are_rejected(self):
        self.write_rows(self.rows())
        for fraction in (0, 1, -0.1, float("nan"), True, "0.8"):
            with self.subTest(fraction=fraction), self.assertRaises(ValueError):
                split_tweets(self.path, train_fraction=fraction)
        with self.assertRaises(ValueError):
            split_tweets_three_way(self.path, train_fraction=0.9, validation_fraction=0.2)
        rows = self.rows()
        rows[0]["Toxicity"] = "2"
        self.write_rows(rows)
        with self.assertRaisesRegex(ValueError, "Toxicity"):
            split_tweets_three_way(self.path)


if __name__ == "__main__":
    unittest.main()
