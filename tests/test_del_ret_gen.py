import unittest

from classifiers.nb_kind_class import NaiveBayesKindClassifier
from gst.del_ret_gen import DeleteRetrieveGenerate, RetrievalMatch, score_toxicity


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

    def test_retrieval_ranks_matches_and_respects_n(self):
        drg = DeleteRetrieveGenerate(KeywordClassifier(lambda text: 0.1), toxic_label=1)
        drg.fit_retrieval([
            "I love playing music",
            "I love playing games",
            "music helps everyone",
        ])
        self.assertEqual(
            drg.retrieve_candidate("LOVE playing MUSIC"),
            [RetrievalMatch("I love playing music", "I love playing music", ())],
        )
        self.assertEqual(
            drg.retrieve_candidate("love playing", n=4),
            [
                RetrievalMatch("I love playing music", "I love playing music", ()),
                RetrievalMatch("I love playing games", "I love playing games", ()),
            ],
        )
        self.assertEqual(drg.retrieve_candidate("unknown words"), [])
        self.assertEqual(drg.retrieve_candidate("!!!"), [])

    def test_retrieval_uses_repeated_tokens_and_stable_ties(self):
        drg = DeleteRetrieveGenerate(KeywordClassifier(lambda text: 0.1), toxic_label=1)
        drg.fit_retrieval(["cat cat dog", "cat dog dog", "cat dog dog"])
        self.assertEqual(
            drg.retrieve_candidate("cat dog dog", n=3),
            [
                RetrievalMatch("cat dog dog", "cat dog dog", ()),
                RetrievalMatch("cat dog dog", "cat dog dog", ()),
                RetrievalMatch("cat cat dog", "cat cat dog", ()),
            ],
        )

    def test_retrieval_accepts_delete_step_skeleton(self):
        classifier = KeywordClassifier(lambda text: 0.9 if "awful" in text else 0.1)
        drg = DeleteRetrieveGenerate(classifier, toxic_label=1)
        drg.fit_retrieval(["you are helpful", "pleasant weather"])
        skeleton = drg.delete_toks("you are awful", threshold=0.5)
        self.assertEqual(skeleton, "you are")
        self.assertEqual(
            drg.retrieve_candidate(skeleton),
            [RetrievalMatch("you are helpful", "you are helpful", ())],
        )

    def test_retrieval_indexes_content_and_returns_kind_attributes(self):
        classifier = KeywordClassifier(
            lambda text: 0.9 if "awful" in text else (0.1 if "nice" in text else 0.6)
        )
        drg = DeleteRetrieveGenerate(classifier, toxic_label=1)
        drg.fit_retrieval(["nice music", "nice games"])
        self.assertEqual(drg.delete_toks("awful music"), "music")
        self.assertEqual(
            drg.retrieve_candidate("music"),
            [RetrievalMatch("nice music", "music", ("nice",))],
        )
        self.assertEqual(drg.retrieve_candidate("nice"), [])

    def test_retrieval_with_fitted_naive_bayes_classifier(self):
        classifier = NaiveBayesKindClassifier().fit(
            ["music nice", "music nice", "games kind",
             "music awful", "games awful", "games awful"],
            [0, 0, 0, 1, 1, 1],
        )
        drg = DeleteRetrieveGenerate(classifier, toxic_label=1)
        drg.fit_retrieval(["music nice", "games kind"], threshold=0.61, max_span_tokens=1)
        self.assertEqual(
            drg.retrieve_candidate("music"),
            [RetrievalMatch("music nice", "music", ("nice",))],
        )

    def test_attributes_preserve_original_order_when_deleted_out_of_order(self):
        classifier = KeywordClassifier(
            lambda text: 0.7 - 0.2 * text.count("nice") - 0.3 * text.count("great")
        )
        drg = DeleteRetrieveGenerate(classifier, toxic_label=1)
        drg.fit_retrieval(
            ["same nice same great"], threshold=0.1, max_span_tokens=1
        )
        self.assertEqual(
            drg.retrieve_candidate("same"),
            [RetrievalMatch("same nice same great", "same same", ("nice", "great"))],
        )

    def test_removed_phrases_do_not_join_across_earlier_deletions(self):
        def toxicity(text):
            words = set(text.split())
            if "very" in words:
                return 0.9
            if words == {"kind", "nice"}:
                return 0.8
            return 0.79 if words else 0.1

        drg = DeleteRetrieveGenerate(KeywordClassifier(toxicity), toxic_label=1)
        skeleton, attributes = drg._delete_toks(
            "kind very nice", 1, 3, 0.1, 0.02, 2
        )
        self.assertEqual(skeleton, "")
        self.assertEqual(attributes, ("kind", "very", "nice"))

    def test_extraction_preserves_word_boundaries_around_empty_brackets(self):
        classifier = KeywordClassifier(lambda text: 0.1 if "nice" in text else 0.8)
        drg = DeleteRetrieveGenerate(classifier, toxic_label=1)
        drg.fit_retrieval(["left(nice)right"])
        self.assertEqual(
            drg.retrieve_candidate("left right"),
            [RetrievalMatch("left(nice)right", "left right", ("nice",))],
        )

    def test_extraction_preserves_adjacent_hashtag_and_surrounding_words(self):
        classifier = KeywordClassifier(lambda text: 0.1 if "#nice" in text else 0.8)
        drg = DeleteRetrieveGenerate(classifier, toxic_label=1)
        drg.fit_retrieval(["left#nice right"])
        self.assertEqual(
            drg.retrieve_candidate("left right"),
            [RetrievalMatch("left#nice right", "left right", ("#nice",))],
        )

    def test_retrieval_selects_opposite_of_configured_toxic_label(self):
        classifier = KeywordClassifier(lambda text: 0.9 if "nice" in text else 0.2)
        drg = DeleteRetrieveGenerate(classifier, toxic_label=0)
        drg.fit_retrieval(["nice music"])
        self.assertEqual(
            drg.retrieve_candidate("music"),
            [RetrievalMatch("nice music", "music", ("nice",))],
        )

    def test_empty_content_is_skipped_and_failed_rebuild_keeps_index(self):
        classifier = KeywordClassifier(lambda text: 0.1 if "nice" in text else 0.8)
        drg = DeleteRetrieveGenerate(classifier, toxic_label=1)
        drg.fit_retrieval(["nice", "nice music"])
        self.assertEqual(
            drg.retrieve_candidate("music"),
            [RetrievalMatch("nice music", "music", ("nice",))],
        )
        with self.assertRaisesRegex(ValueError, "no candidates"):
            drg.fit_retrieval(["nice"])
        self.assertEqual(drg.retrieve_candidate("music")[0].tweet, "nice music")

    def test_retrieval_requires_valid_inputs_and_keeps_old_index_on_failure(self):
        drg = DeleteRetrieveGenerate(KeywordClassifier(lambda text: 0.1), toxic_label=1)
        with self.assertRaisesRegex(ValueError, "fit_retrieval"):
            drg.retrieve_candidate("hello")
        for candidates in ([], ["valid", "!!!"]):
            with self.assertRaises(ValueError):
                drg.fit_retrieval(candidates)
        for candidates in ("not a corpus", [1]):
            with self.assertRaises(TypeError):
                drg.fit_retrieval(candidates)
        drg.fit_retrieval(["hello friend"])
        with self.assertRaises(ValueError):
            drg.fit_retrieval([""])
        self.assertEqual(
            drg.retrieve_candidate("hello"),
            [RetrievalMatch("hello friend", "hello friend", ())],
        )
        for n in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                drg.retrieve_candidate("hello", n)
        with self.assertRaises(TypeError):
            drg.retrieve_candidate(None)


if __name__ == "__main__":
    unittest.main()
