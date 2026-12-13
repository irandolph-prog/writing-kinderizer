import csv
import tempfile
import unittest
from pathlib import Path

from train_split import split_tweets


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


if __name__ == "__main__":
    unittest.main()
