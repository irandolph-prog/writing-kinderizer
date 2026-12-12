import contextlib
import io
import random
import sys
import types
import unittest
from unittest.mock import patch

from gst.del_ret_gen import DeleteRetrieveGenerate
from gst.evaluate_delete import (
    deleted_tokens,
    lexicon_scores,
    main,
    make_outputs,
    read_rows,
    summarize,
    tokens,
)


class KeywordClassifier:
    def predict_proba(self, texts):
        scores = [min(0.2 + 0.3 * text.count("awful"), 0.95) for text in texts]
        return [(1 - score, score) for score in scores]


class StyleClassifier:
    def predict_proba(self, texts):
        return [(0.3 if "awful" in text else 0.9, 0.7 if "awful" in text else 0.1)
                for text in texts]


class EvaluateDeleteTests(unittest.TestCase):
    def test_matched_budgets_and_seeded_random_baseline(self):
        texts = ["awful awful nice", "awful kind words", "nice words"]
        lexicon, unseen = lexicon_scores(
            ["awful awful cruel", "nice kind"], [1, 0]
        )
        deleter = DeleteRetrieveGenerate(KeywordClassifier(), toxic_label=1)

        def run():
            return make_outputs(
                texts, deleter, lexicon, unseen, random.Random(12),
                max_deletions=2, threshold=0.25, max_span_tokens=1,
            )

        outputs = run()
        self.assertEqual(outputs, run())
        self.assertEqual(outputs["no-op"], texts)
        self.assertEqual(outputs["lexicon"][0], "nice")
        for index, text in enumerate(texts):
            budget = sum(deleted_tokens(text, outputs["delete"][index]).values())
            for name in ("random", "lexicon"):
                self.assertEqual(
                    sum(deleted_tokens(text, outputs[name][index]).values()), budget
                )
        self.assertEqual(outputs["delete"][2], texts[2])

    def test_metrics_use_independent_evaluator_and_count_empty_outputs(self):
        originals = ["awful awful", "kind"]
        outputs = {"delete": ["", "kind"], "no-op": originals}
        results = summarize(originals, outputs, KeywordClassifier(), StyleClassifier(), 0.5, 2)
        result = results["delete"]
        self.assertAlmostEqual(result["before_mean"], 0.5)
        self.assertAlmostEqual(result["after_mean"], 0.2)
        self.assertEqual(result["below_threshold"], 1.0)
        self.assertAlmostEqual(result["style_before_mean"], 0.4)
        self.assertAlmostEqual(result["style_after_mean"], 0.1)
        self.assertEqual(result["style_shift"], 0.5)
        self.assertEqual(result["emptied"], 0.5)
        self.assertEqual(result["tokens_kept"], 0.5)
        self.assertEqual(result["token_overlap"], 0.5)
        self.assertEqual(result["mean_deleted"], 1.0)
        self.assertEqual(result["top_deleted"], [("awful", 2)])
        self.assertEqual(results["no-op"]["mean_deleted"], 0)

    def test_empty_token_input_and_repeated_words(self):
        self.assertEqual(tokens("@Name can't #Go"), ["@name", "can't", "#go"])
        self.assertEqual(deleted_tokens("same same other", "same other"), {"same": 1})
        results = summarize(
            [""], {"no-op": [""]}, KeywordClassifier(), StyleClassifier(), 0.5, 3
        )
        self.assertEqual(results["no-op"]["tokens_kept"], 1)
        self.assertEqual(results["no-op"]["token_overlap"], 1)
        with self.assertRaisesRegex(ValueError, "not present"):
            deleted_tokens("one", "two")

    def test_lexicon_ranks_unkind_words_higher(self):
        scores, unseen = lexicon_scores(["awful awful", "kind kind"], [1, 0])
        self.assertGreater(scores["awful"], scores["kind"])
        self.assertGreater(scores["awful"], unseen)

    def test_rows_reject_invalid_values(self):
        self.assertEqual(read_rows([{"tweet": "hi", "Toxicity": "0"}]), (["hi"], [0]))
        for row in ({"tweet": "", "Toxicity": "0"}, {"tweet": "hi", "Toxicity": "2"}):
            with self.assertRaises(ValueError):
                read_rows([row])

    def test_cli_uses_unkind_test_rows_and_separate_bayesian_evaluator(self):
        train = [
            {"tweet": "awful horrible", "Toxicity": "1"},
            {"tweet": "nice kind", "Toxicity": "0"},
        ]
        test = [
            {"tweet": "awful", "Toxicity": "1"},
            {"tweet": "awful horrible", "Toxicity": "1"},
            {"tweet": "nice", "Toxicity": "0"},
        ]
        fitted = []

        class FakeBayesian(StyleClassifier):
            def __init__(self, n_samples, random_seed):
                self.settings = (n_samples, random_seed)

            def fit(self, texts, labels):
                fitted.append((texts, labels, self.settings))
                return self

        fake_module = types.ModuleType("classifiers.bayesian_nb_kind_class")
        fake_module.BayesianNaiveBayesKindClassifier = FakeBayesian
        with patch("gst.evaluate_delete.split_tweets", return_value=(train, test)), \
                patch.dict(sys.modules, {"classifiers.bayesian_nb_kind_class": fake_module}), \
                contextlib.redirect_stdout(io.StringIO()) as stdout:
            main(["--limit", "1", "--seed", "7", "--draws", "4", "--examples", "1"])

        self.assertEqual(fitted, [(["awful horrible", "nice kind"], [1, 0], (4, 7))])
        output = stdout.getvalue()
        self.assertIn("Evaluating 1 held-out unkind tweets", output)
        self.assertIn("Separate Bayesian evaluator", output)
        self.assertIn("lexicon", output)
        self.assertIn("Example 1:", output)


if __name__ == "__main__":
    unittest.main()
