"""Independent content, style, and fluency checks for rewrite candidates."""

import math
from dataclasses import dataclass

from gst.del_ret_gen import score_toxicity
from gst.text_constraints import missing_anchors


@dataclass(frozen=True)
class CandidateAssessment:
    text: str
    accepted: bool
    unkind_probability: float
    entailment_score: float
    fluency_loss: float
    reasons: tuple[str, ...]


class TransformerEntailmentScorer:
    """Bidirectional NLI entailment probabilities from a sequence classifier."""

    def __init__(self, model, tokenizer, device):
        self.model = model.to(device)
        self.model.eval()
        self.tokenizer = tokenizer
        self.device = device
        labels = self.model.config.id2label
        self.entailment_index = next(
            (
                int(index) for index, label in labels.items()
                if "entail" in str(label).casefold()
            ),
            None,
        )
        if self.entailment_index is None:
            raise ValueError("NLI model must expose an entailment label")

    @classmethod
    def from_pretrained(
        cls, model_name="cross-encoder/nli-deberta-v3-base", *, device=None
    ):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        return cls(
            AutoModelForSequenceClassification.from_pretrained(model_name),
            AutoTokenizer.from_pretrained(model_name),
            torch.device(device),
        )

    def score(self, premise, hypothesis):
        import torch

        encoded = self.tokenizer(
            premise, hypothesis, return_tensors="pt", truncation=True, max_length=512
        )
        encoded = {name: value.to(self.device) for name, value in encoded.items()}
        with torch.no_grad():
            probabilities = self.model(**encoded).logits.softmax(dim=-1)[0]
        score = float(probabilities[self.entailment_index].item())
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError("NLI model returned an invalid entailment probability")
        return score


class CausalLanguageModelFluencyScorer:
    """Score average token loss and calibrate a cutoff on kind reference tweets."""

    def __init__(self, model, tokenizer, device):
        self.model = model.to(device)
        self.model.eval()
        self.tokenizer = tokenizer
        self.device = device

    @classmethod
    def from_pretrained(cls, model_name="distilgpt2", *, device=None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForCausalLM.from_pretrained(model_name)
        return cls(model, tokenizer, torch.device(device))

    def score(self, text):
        import torch

        encoded = self.tokenizer(
            text, return_tensors="pt", truncation=True, max_length=512
        )
        input_ids = encoded["input_ids"].to(self.device)
        if input_ids.shape[1] < 2:
            return float("inf")
        with torch.no_grad():
            loss = self.model(input_ids=input_ids, labels=input_ids).loss
        score = float(loss.item())
        if not math.isfinite(score):
            raise ValueError("language model returned an invalid fluency loss")
        return score

    def calibrate(self, kind_reference_tweets, *, percentile=95):
        """Return the requested percentile of in-domain kind-tweet token losses."""
        if (
            isinstance(percentile, bool)
            or not isinstance(percentile, (int, float))
            or not math.isfinite(percentile)
            or not 0 < percentile <= 100
        ):
            raise ValueError("percentile must be greater than 0 and at most 100")
        texts = list(kind_reference_tweets)
        if len(texts) < 5 or any(not isinstance(text, str) or not text.strip()
                                 for text in texts):
            raise ValueError("at least five nonempty kind reference tweets are required")
        scores = sorted(self.score(text) for text in texts)
        if any(not math.isfinite(score) for score in scores):
            raise ValueError("kind reference tweets must produce finite fluency scores")
        index = math.ceil(percentile * len(scores) / 100) - 1
        return scores[index]


class CandidateVerifier:
    """Require preservation, kindness, and fluency checks to pass together."""

    def __init__(
        self,
        kindness_classifier,
        entailment_scorer,
        fluency_scorer,
        *,
        min_entailment=0.65,
        max_fluency_loss,
        max_unkind_probability=0.5,
    ):
        for name, value in (
            ("min_entailment", min_entailment),
            ("max_unkind_probability", max_unkind_probability),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or not 0 <= value <= 1
            ):
                raise ValueError(f"{name} must be between 0 and 1")
        if (
            isinstance(max_fluency_loss, bool)
            or not isinstance(max_fluency_loss, (int, float))
            or not math.isfinite(max_fluency_loss)
            or max_fluency_loss < 0
        ):
            raise ValueError("max_fluency_loss must be a nonnegative finite number")
        self.kindness_classifier = kindness_classifier
        self.entailment_scorer = entailment_scorer
        self.fluency_scorer = fluency_scorer
        self.min_entailment = min_entailment
        self.max_fluency_loss = max_fluency_loss
        self.max_unkind_probability = max_unkind_probability

    def assess(self, original, candidate, *, semantic_source=None):
        if not isinstance(original, str) or not original.strip():
            raise ValueError("original must be a nonempty string")
        if not isinstance(candidate, str):
            raise TypeError("candidate must be a string")
        if not candidate.strip():
            return CandidateAssessment(
                candidate, False, 1.0, 0.0, float("inf"), ("empty",)
            )
        semantic_source = original if semantic_source is None else semantic_source
        if not isinstance(semantic_source, str) or not semantic_source.strip():
            return CandidateAssessment(
                candidate, False, 1.0, 0.0, float("inf"), ("empty_content_skeleton",)
            )

        missing = missing_anchors(original, candidate)
        entailment = min(
            self.entailment_scorer.score(semantic_source, candidate),
            self.entailment_scorer.score(candidate, semantic_source),
        )
        fluency = self.fluency_scorer.score(candidate)
        unkind = score_toxicity(candidate, self.kindness_classifier, toxic_label=1)
        reasons = []
        if missing:
            reasons.append("missing_" + "_".join(missing))
        if candidate.strip().casefold() == original.strip().casefold():
            reasons.append("unchanged")
        if entailment < self.min_entailment:
            reasons.append("meaning_below_threshold")
        if fluency > self.max_fluency_loss:
            reasons.append("fluency_above_threshold")
        if unkind > self.max_unkind_probability:
            reasons.append("unkind_above_threshold")
        return CandidateAssessment(
            candidate, not reasons, unkind, entailment, fluency, tuple(reasons)
        )
