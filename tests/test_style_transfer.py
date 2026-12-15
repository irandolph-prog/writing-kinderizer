import importlib.util
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from gst.del_ret_gen import RetrievalMatch
from gst.style_transfer import (
    NoKindRewriteError,
    StyleTransferPipeline,
)
from gst.train_generator import MARKERS


HAS_TORCH = importlib.util.find_spec("torch") is not None


class FakeGate:
    @staticmethod
    def predict_proba(texts):
        return [
            (0.1, 0.9) if "bad" in text else (0.9, 0.1)
            for text in texts
        ]


class FakeTokenizer:
    unk_token_id = 0
    eos_token_id = 4
    pad_token_id = 5

    def __init__(self, decoded="nice rewrite"):
        self.marker_ids = dict(zip(MARKERS, range(1, len(MARKERS) + 1)))
        self.decoded = decoded

    def convert_tokens_to_ids(self, marker):
        return self.marker_ids.get(marker, self.unk_token_id)

    @staticmethod
    def encode(text, add_special_tokens=False):
        return [10] if text else []

    def decode(self, token_ids, **kwargs):
        return self.decoded if token_ids else ""


class FakeGenerator:
    def __init__(self):
        self.calls = 0

    def generate(self, input_ids, **kwargs):
        import torch

        self.calls += 1
        continuation = torch.tensor(
            [[6, kwargs["eos_token_id"]]], dtype=torch.long, device=input_ids.device
        )
        return SimpleNamespace(
            sequences=torch.cat((input_ids, continuation), dim=1),
            sequences_scores=torch.tensor([-0.1], device=input_ids.device),
        )


class FakeRetriever:
    def __init__(self, skeleton, matches):
        self.skeleton = skeleton
        self.matches = matches
        self.delete_calls = 0
        self.retrieve_calls = 0

    def _delete_toks(self, text, label, **kwargs):
        self.delete_calls += 1
        self.asserted_label = label
        return self.skeleton, ()

    def retrieve_candidate(self, skeleton, n):
        self.retrieve_calls += 1
        return self.matches[:n]


@unittest.skipUnless(HAS_TORCH, "PyTorch is required for generation")
class StyleTransferTests(unittest.TestCase):
    def make_pipeline(self, *, decoded="source phrase nice rewrite", skeleton="source phrase",
                      matches=None):
        import torch

        generator = FakeGenerator()
        retriever = FakeRetriever(skeleton, matches or [])
        pipeline = StyleTransferPipeline(
            FakeGate(), retriever, generator, FakeTokenizer(decoded),
            device=torch.device("cpu"), context_limit=32,
            deletion_settings={
                "max_deletions": 3, "threshold": 0.5,
                "min_gain": 0.02, "max_span_tokens": 3,
            },
        )
        return pipeline, retriever, generator

    def test_kind_tweet_is_returned_unchanged_without_pipeline_work(self):
        pipeline, retriever, generator = self.make_pipeline()

        result = pipeline.transfer("nice original")

        self.assertEqual(result.text, "nice original")
        self.assertEqual((result.label_before, result.label_after), (0, 0))
        self.assertFalse(result.changed)
        self.assertEqual(result.method, "unchanged")
        self.assertEqual((retriever.delete_calls, generator.calls), (0, 0))

    def test_unkind_tweet_returns_generated_candidate_passing_kind_gate(self):
        pipeline, retriever, generator = self.make_pipeline(
            matches=[RetrievalMatch("nice source", "source", ("nice",))]
        )

        result = pipeline.transfer("bad source")

        self.assertEqual(result.text, "source phrase nice rewrite")
        self.assertEqual((result.label_before, result.label_after), (1, 0))
        self.assertTrue(result.changed)
        self.assertEqual(result.method, "generated")
        self.assertGreaterEqual(result.content_overlap, pipeline.min_content_overlap)
        self.assertEqual(retriever.asserted_label, 1)
        self.assertEqual(generator.calls, 1)

    def test_unaccepted_generation_falls_back_to_kind_retrieval_candidate(self):
        pipeline, _, _ = self.make_pipeline(
            decoded="bad generated output",
            skeleton="bad source",
            matches=[RetrievalMatch("nice source", "source", ("nice",))],
        )

        result = pipeline.transfer("bad source")

        self.assertEqual(result.text, "nice source")
        self.assertEqual(result.label_after, 0)
        self.assertEqual(result.method, "retrieved")

    def test_raises_instead_of_returning_candidate_rejected_by_kind_gate(self):
        pipeline, _, _ = self.make_pipeline(
            decoded="bad generated output",
            skeleton="bad source",
            matches=[RetrievalMatch("bad retrieval", "source", ())],
        )

        with self.assertRaises(NoKindRewriteError):
            pipeline.transfer("bad source")


if __name__ == "__main__":
    unittest.main()
