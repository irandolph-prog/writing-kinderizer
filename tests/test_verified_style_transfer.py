import unittest
from unittest.mock import patch

from gst.del_ret_gen import DeleteRetrieveGenerate
from gst.quality import CandidateVerifier, CausalLanguageModelFluencyScorer
from gst.verified_style_transfer import (
    GenerationRequest,
    HuggingFaceCandidateGenerator,
    StyleTransferPipeline,
)
from gst.text_constraints import extract_protected_anchors, missing_anchors


class ProbabilityClassifier:
    def __init__(self, unkind_probability):
        self.unkind_probability = unkind_probability

    def predict_proba(self, texts):
        return [
            (1 - self.unkind_probability(text), self.unkind_probability(text))
            for text in texts
        ]


class Gate:
    def predict(self, texts):
        return [int("awful" in text) for text in texts]


class FixedEntailment:
    def __init__(self, score=0.9):
        self.value = score
        self.pairs = []

    def score(self, premise, hypothesis):
        self.pairs.append((premise, hypothesis))
        return self.value


class FixedFluency:
    def __init__(self, score=1.0):
        self.value = score

    def score(self, text):
        return self.value


class MappedFluency:
    def score(self, text):
        return 2.0 if "clearly" in text else 1.0


class FixedGenerator:
    def __init__(self, candidates):
        self.candidates = candidates
        self.calls = 0

    def generate(self, request, *, num_candidates):
        self.calls += 1
        return self.candidates


class TextConstraintTests(unittest.TestCase):
    def test_extracts_entities_numbers_and_negation(self):
        anchors = extract_protected_anchors(
            "NASA didn't launch 1,200 satellites in 2024."
        )
        self.assertIn("nasa", anchors.entities)
        self.assertEqual(anchors.numbers, ("1200", "2024"))
        self.assertEqual(anchors.negations, ("not",))
        self.assertEqual(
            missing_anchors(
                "NASA didn't launch 1,200 satellites in 2024.",
                "NASA did not launch 1200 satellites in 2024.",
            ),
            (),
        )
        self.assertIn(
            "negation",
            missing_anchors("NASA didn't launch 1,200 satellites", "NASA launched 2"),
        )

    def test_deletion_does_not_remove_protected_content(self):
        classifier = ProbabilityClassifier(
            lambda text: 0.9 if "awful" in text else 0.1
        )
        drg = DeleteRetrieveGenerate(classifier, toxic_label=1)
        skeleton, attributes = drg.delete_toks_with_attributes(
            "NASA did not use 2 awful plans", max_deletions=3
        )
        self.assertNotIn("awful", skeleton)
        self.assertIn("NASA", skeleton)
        self.assertIn("not", skeleton)
        self.assertIn("2", skeleton)
        self.assertEqual(attributes, ("awful",))

    def test_retrieval_attribute_extraction_preserves_protected_content(self):
        classifier = ProbabilityClassifier(
            lambda text: 0.1 if "NASA" in text and "kind" in text else 0.9
        )
        drg = DeleteRetrieveGenerate(classifier, toxic_label=1)
        drg.fit_retrieval(
            ["NASA kind music"], max_deletions=2, max_span_tokens=1
        )
        self.assertEqual(
            drg.retrieve_candidate("NASA music")[0].attributes, ("kind",)
        )

    def test_instruction_prompt_includes_source_and_protected_anchors(self):
        generator = object.__new__(HuggingFaceCandidateGenerator)
        generator.mode = "instruction"
        generator.tokenizer = type("Tokenizer", (), {"chat_template": None})()
        request = GenerationRequest(
            original="NASA did not launch 2 rockets",
            skeleton="NASA did not launch rockets",
            attributes=("thoughtful",),
            retrieved_matches=(),
            protected_anchors=extract_protected_anchors(
                "NASA did not launch 2 rockets"
            ),
        )
        prompt = generator._prompt(request)
        self.assertIn("Original tweet: NASA did not launch 2 rockets", prompt)
        self.assertIn("Protected names/handles: nasa", prompt)
        self.assertIn("Protected numbers: 2", prompt)
        self.assertIn("Protected negation cues: not", prompt)

    def test_fluency_calibration_uses_requested_kind_reference_percentile(self):
        scorer = object.__new__(CausalLanguageModelFluencyScorer)
        scorer.score = lambda text: float(len(text))
        references = ["a", "bb", "ccc", "dddd", "eeeee"]
        self.assertEqual(scorer.calibrate(references, percentile=60), 3.0)
        with self.assertRaisesRegex(ValueError, "at least five"):
            scorer.calibrate(references[:4])


class StyleTransferTests(unittest.TestCase):
    def make_verifier(self, classifier):
        return CandidateVerifier(
            classifier,
            FixedEntailment(),
            FixedFluency(),
            min_entailment=0.65,
            max_fluency_loss=2.0,
        )

    def make_drg(self, probability):
        classifier = ProbabilityClassifier(probability)
        drg = DeleteRetrieveGenerate(classifier, toxic_label=1)
        drg.fit_retrieval(["NASA did not launch 3 kind rockets"])
        return drg, classifier

    def test_kind_tweet_passes_through_without_running_generation(self):
        drg, classifier = self.make_drg(lambda text: 0.1)
        generator = FixedGenerator(["replacement"])
        pipeline = StyleTransferPipeline(
            Gate(), drg, [generator], self.make_verifier(classifier)
        )
        original = "a kind tweet"
        with patch.object(
            drg, "delete_toks_with_attributes",
            side_effect=AssertionError("GST must not run"),
        ):
            result = pipeline.transfer(original)
        self.assertEqual((result.text, result.status), (original, "passed_through"))
        self.assertEqual(generator.calls, 0)

    def test_no_kind_attributes_returns_explicit_no_rewrite(self):
        drg, classifier = self.make_drg(lambda text: 0.8)
        generator = FixedGenerator(["replacement"])
        pipeline = StyleTransferPipeline(
            Gate(), drg, [generator], self.make_verifier(classifier)
        )
        result = pipeline.transfer("an awful sentence")
        self.assertEqual(result.status, "no_rewrite")
        self.assertEqual(result.reason, "no_usable_kind_attributes")
        self.assertEqual(result.text, "an awful sentence")
        self.assertEqual(generator.calls, 0)

    def test_meaning_failure_returns_best_effort_candidate(self):
        probability = lambda text: (
            0.9 if "awful" in text else (0.1 if "kind" in text else 0.5)
        )
        drg, classifier = self.make_drg(probability)
        generator = FixedGenerator(["NASA launched 3 rockets"])
        pipeline = StyleTransferPipeline(
            Gate(), drg, [generator], self.make_verifier(classifier)
        )
        original = "NASA did not launch 3 awful rockets"
        result = pipeline.transfer(original)
        self.assertEqual(result.status, "best_effort")
        self.assertEqual(result.reason, "no_candidate_passed_quality_checks")
        self.assertEqual(result.text, "NASA launched 3 rockets")
        self.assertIn("negation", result.assessments[0].reasons[0])

    def test_no_generated_candidates_reports_no_rewrite(self):
        probability = lambda text: (
            0.9 if "awful" in text else (0.1 if "kind" in text else 0.5)
        )
        drg, classifier = self.make_drg(probability)
        pipeline = StyleTransferPipeline(
            Gate(), drg, [FixedGenerator([])], self.make_verifier(classifier)
        )

        result = pipeline.transfer("NASA did not launch 3 awful rockets")

        self.assertEqual(result.status, "no_rewrite")
        self.assertEqual(result.reason, "no_candidates_generated")

    def test_best_effort_selects_the_best_scoring_rejected_candidate(self):
        probability = lambda text: (
            0.9 if "awful" in text else (0.1 if "kind" in text else 0.5)
        )
        drg, classifier = self.make_drg(probability)
        verifier = CandidateVerifier(
            classifier,
            FixedEntailment(),
            MappedFluency(),
            min_entailment=0.65,
            max_fluency_loss=0.5,
        )
        generator = FixedGenerator([
            "NASA did not launch 3 rockets clearly",
            "NASA did not launch 3 rockets",
        ])
        pipeline = StyleTransferPipeline(
            Gate(), drg, [generator], verifier
        )

        result = pipeline.transfer("NASA did not launch 3 awful rockets")

        self.assertEqual(result.status, "best_effort")
        self.assertEqual(result.text, "NASA did not launch 3 rockets")
        self.assertTrue(all(not item.accepted for item in result.assessments))

    def test_best_candidate_is_selected_after_all_quality_checks(self):
        probability = lambda text: (
            0.9 if "awful" in text else (0.1 if "kind" in text else 0.5)
        )
        drg, classifier = self.make_drg(probability)
        verifier = CandidateVerifier(
            classifier,
            FixedEntailment(),
            MappedFluency(),
            min_entailment=0.65,
            max_fluency_loss=2.0,
        )
        generator = FixedGenerator([
            "NASA did not launch 3 rockets clearly",
            "NASA did not launch 3 rockets",
        ])
        pipeline = StyleTransferPipeline(
            Gate(), drg, [generator], verifier
        )
        result = pipeline.transfer("NASA did not launch 3 awful rockets")
        self.assertEqual(result.status, "rewritten")
        self.assertEqual(result.text, "NASA did not launch 3 rockets")
        self.assertEqual(len(result.assessments), 2)

    def test_nli_checks_the_content_skeleton_not_removed_style_words(self):
        classifier = ProbabilityClassifier(lambda text: 0.1)
        entailment = FixedEntailment()
        verifier = CandidateVerifier(
            classifier,
            entailment,
            FixedFluency(),
            min_entailment=0.65,
            max_fluency_loss=2.0,
        )
        verifier.assess(
            "NASA is awful and the plan failed in 2024.",
            "NASA's plan failed in 2024.",
            semantic_source="NASA plan failed 2024",
        )
        self.assertEqual(
            entailment.pairs,
            [
                ("NASA plan failed 2024", "NASA's plan failed in 2024."),
                ("NASA's plan failed in 2024.", "NASA plan failed 2024"),
            ],
        )

    def test_identical_source_is_not_reported_as_a_rewrite(self):
        classifier = ProbabilityClassifier(lambda text: 0.1)
        assessment = self.make_verifier(classifier).assess(
            "A critical tweet", "a critical tweet"
        )
        self.assertFalse(assessment.accepted)
        self.assertIn("unchanged", assessment.reasons)


if __name__ == "__main__":
    unittest.main()
