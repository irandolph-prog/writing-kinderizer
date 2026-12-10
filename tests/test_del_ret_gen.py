import unittest

from gst.del_ret_gen import DeleteRetrieveGenerate, score_toxicity


class KeywordClassifier:
    def __init__(self, score):
        self.score = score

    def predict_proba(self, texts):
        return [(1 - self.score(text), self.score(text)) for text in texts]


class DeleteRetrieveGenerateTests(unittest.TestCase):
    def test_score_toxicity_uses_explicit_label(self):
        classifier = KeywordClassifier(lambda text: 0.8 if "awful" in text else 0.2)

        self.assertAlmostEqual(score_toxicity("awful", classifier, 1), 0.8)
        self.assertAlmostEqual(score_toxicity("awful", classifier, 0), 0.2)
        self.assertEqual(score_toxicity(["awful", "nice"], classifier, 1), [0.8, 0.2])

    def test_deletes_contributing_word_and_stops_below_threshold(self):
        classifier = KeywordClassifier(
            lambda text: min(0.2 + 0.3 * text.count("awful"), 0.95)
        )
        drg = DeleteRetrieveGenerate(classifier, toxic_label=1)

        self.assertEqual(
            drg.delete_toks("you are awful", threshold=0.25),
            "you are",
        )

    def test_deletes_interacting_phrase_when_it_has_greater_gain_per_word(self):
        def toxicity(text):
            has_awful = "awful" in text
            has_jerk = "jerk" in text
            if has_awful and has_jerk:
                return 0.9
            if has_awful or has_jerk:
                return 0.8
            return 0.2

        drg = DeleteRetrieveGenerate(KeywordClassifier(toxicity), toxic_label=1)

        self.assertEqual(
            drg.delete_toks(
                "you are awful jerk",
                threshold=0.1,
                max_deletions=2,
                max_span_tokens=2,
            ),
            "you are",
        )

    def test_stops_when_no_removal_improves_score(self):
        drg = DeleteRetrieveGenerate(KeywordClassifier(lambda text: 0.8), toxic_label=1)

        self.assertEqual(drg.delete_toks("keep these words"), "keep these words")

    def test_respects_deletion_budget(self):
        classifier = KeywordClassifier(
            lambda text: min(0.2 + 0.3 * text.count("awful"), 0.95)
        )
        drg = DeleteRetrieveGenerate(classifier, toxic_label=1)

        self.assertEqual(
            drg.delete_toks(
                "awful awful",
                max_deletions=1,
                threshold=0.1,
                max_span_tokens=1,
            ),
            "awful",
        )


if __name__ == "__main__":
    unittest.main()
