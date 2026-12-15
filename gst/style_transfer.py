"""End-to-end, classifier-checked Delete-Retrieve-Generate style transfer."""

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from gst.classifier_artifacts import _sha256, load_classifiers
from gst.del_ret_gen import DeleteRetrieveGenerate, _WORD_PATTERN, score_toxicity
from gst.train_generator import MARKERS, load_saved_rows


class NoKindRewriteError(ValueError):
    """Raised when no generated or fallback candidate passes the kind gate."""


@dataclass(frozen=True)
class TransferResult:
    text: str
    label_before: int
    label_after: int
    toxicity_before: float
    toxicity_after: float
    content_overlap: float
    changed: bool
    method: str
    retrieved_candidates: int
    generated_candidates: int


class StyleTransferPipeline:
    def __init__(
        self, gate, retriever, generator, tokenizer, *, device, context_limit,
        deletion_settings, retrieval_n=3, num_beams=4, max_new_tokens=64,
        min_content_overlap=0.2,
    ):
        for value, name in (
            (retrieval_n, "retrieval_n"),
            (num_beams, "num_beams"),
            (max_new_tokens, "max_new_tokens"),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if context_limit < 2:
            raise ValueError("context_limit must be at least 2")
        if (isinstance(min_content_overlap, bool)
                or not isinstance(min_content_overlap, (int, float))
                or not 0 <= min_content_overlap <= 1):
            raise ValueError("min_content_overlap must be between 0 and 1")
        token_ids = [tokenizer.convert_tokens_to_ids(marker) for marker in MARKERS]
        if len(set(token_ids)) != len(MARKERS) or any(
            token_id is None or token_id == tokenizer.unk_token_id for token_id in token_ids
        ):
            raise ValueError("tokenizer is missing distinct generator markers")
        if tokenizer.eos_token_id != token_ids[3] or tokenizer.pad_token_id != token_ids[4]:
            raise ValueError("tokenizer EOS/PAD IDs do not match the generator markers")

        self.gate = gate
        self.retriever = retriever
        self.generator = generator
        self.tokenizer = tokenizer
        self.device = device
        self.context_limit = context_limit
        self.deletion_settings = dict(deletion_settings)
        self.retrieval_n = retrieval_n
        self.num_beams = num_beams
        self.max_new_tokens = max_new_tokens
        self.min_content_overlap = min_content_overlap
        self.marker_ids = token_ids

    def _generate(self, skeleton, match):
        import torch

        attrs_id, content_id, start_id, eos_id, pad_id = self.marker_ids
        prompt = (
            [attrs_id]
            + self.tokenizer.encode(" ".join(match.attributes), add_special_tokens=False)
            + [content_id]
            + self.tokenizer.encode(skeleton, add_special_tokens=False)
            + [start_id]
        )
        available = self.context_limit - len(prompt)
        if available < 1:
            return []
        input_ids = torch.tensor([prompt], dtype=torch.long, device=self.device)
        result = self.generator.generate(
            input_ids=input_ids,
            attention_mask=torch.ones_like(input_ids),
            num_beams=self.num_beams,
            num_return_sequences=self.num_beams,
            do_sample=False,
            early_stopping=True,
            max_new_tokens=min(self.max_new_tokens, available),
            eos_token_id=eos_id,
            pad_token_id=pad_id,
            return_dict_in_generate=True,
            output_scores=True,
        )
        scores = result.sequences_scores
        candidates = []
        for index, sequence in enumerate(result.sequences):
            generated_ids = sequence[len(prompt):].tolist()
            if eos_id in generated_ids:
                generated_ids = generated_ids[:generated_ids.index(eos_id)]
            text = self.tokenizer.decode(
                generated_ids, skip_special_tokens=True,
                clean_up_tokenization_spaces=True,
            ).strip()
            score = float(scores[index].item()) if scores is not None else 0.0
            if text:
                candidates.append((text, score))
        return candidates

    @staticmethod
    def _overlap(left, right):
        left_counts = Counter(
            match.group().casefold() for match in _WORD_PATTERN.finditer(left)
        )
        right_counts = Counter(
            match.group().casefold() for match in _WORD_PATTERN.finditer(right)
        )
        union = sum((left_counts | right_counts).values())
        intersection = sum((left_counts & right_counts).values())
        return intersection / union if union else 0.0

    def _result(self, original, output, input_score, output_score, content_overlap,
                method, retrieved, generated):
        label_before = int(input_score > 0.5)
        label_after = int(output_score > 0.5)
        if label_after != 0:
            raise RuntimeError("refusing to return an output rejected by the kind gate")
        return TransferResult(
            text=output,
            label_before=label_before,
            label_after=label_after,
            toxicity_before=input_score,
            toxicity_after=output_score,
            content_overlap=content_overlap,
            changed=output != original,
            method=method,
            retrieved_candidates=retrieved,
            generated_candidates=generated,
        )

    def transfer(self, text):
        if not isinstance(text, str) or not text.strip():
            raise ValueError("text must be a nonempty string")
        input_score = float(score_toxicity(text, self.gate, toxic_label=1))
        if input_score <= 0.5:
            overlap = self._overlap(text, text)
            return self._result(
                text, text, input_score, input_score, overlap, "unchanged", 0, 0
            )

        skeleton, _ = self.retriever._delete_toks(
            text, 1, **self.deletion_settings
        )
        matches = self.retriever.retrieve_candidate(skeleton, n=self.retrieval_n)
        generated = [
            (candidate, beam_score)
            for match in matches
            for candidate, beam_score in self._generate(skeleton, match)
        ]
        generated_texts = [candidate for candidate, _ in generated]
        generated_scores = score_toxicity(generated_texts, self.gate, 1)
        accepted = []
        for (candidate, beam_score), score in zip(generated, generated_scores):
            overlap = self._overlap(skeleton, candidate)
            if score <= 0.5 and overlap >= self.min_content_overlap:
                accepted.append((candidate, beam_score, score, overlap))
        if accepted:
            output, _, score, _ = min(
                accepted, key=lambda item: (-item[3], item[2], -item[1])
            )
            return self._result(
                text, output, input_score, score, self._overlap(skeleton, output),
                "generated", len(matches), len(generated),
            )

        if skeleton.strip() and _WORD_PATTERN.search(skeleton):
            skeleton_score = float(score_toxicity(skeleton, self.gate, 1))
            if skeleton_score <= 0.5:
                return self._result(
                    text, skeleton, input_score, skeleton_score,
                    self._overlap(skeleton, skeleton), "deleted",
                    len(matches), len(generated),
                )

        retrieved = [match.tweet for match in matches]
        retrieved_scores = score_toxicity(retrieved, self.gate, 1)
        safe_retrievals = [
            (candidate, score, self._overlap(skeleton, candidate), index)
            for index, (candidate, score) in enumerate(zip(retrieved, retrieved_scores))
            if score <= 0.5
            and self._overlap(skeleton, candidate) >= self.min_content_overlap
        ]
        if safe_retrievals:
            output, score, _, _ = min(
                safe_retrievals, key=lambda item: (-item[2], item[1], item[3])
            )
            return self._result(
                text, output, input_score, score, self._overlap(skeleton, output),
                "retrieved", len(matches), len(generated),
            )
        raise NoKindRewriteError(
            "no generated, deleted, or retrieved candidate passed the kind gate"
        )


def load_style_transfer(
    data_path, classifier_dir, generator_dir, *, retrieval_n=3, num_beams=4,
    max_new_tokens=64, min_content_overlap=0.2,
):
    """Load verified artifacts and build retrieval from trusted kind training rows."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from gst.train_generator import load_saved_rows

    classifier_dir = Path(classifier_dir)
    generator_dir = Path(generator_dir)
    classifier_metadata_path = classifier_dir / "metadata.json"
    with classifier_metadata_path.open(encoding="utf-8") as source:
        classifier_metadata = json.load(source)
    with (generator_dir / "metadata.json").open(encoding="utf-8") as source:
        generator_metadata = json.load(source)

    if generator_metadata["model"] != "openai-gpt":
        raise ValueError("style transfer requires a trained openai-gpt checkpoint")
    if generator_metadata["classifier_metadata_sha256"] != _sha256(classifier_metadata_path):
        raise ValueError("generator checkpoint was trained with different classifier metadata")
    if generator_metadata["classifier_sha256"] != classifier_metadata["sha256"]:
        raise ValueError("generator checkpoint classifier checksums do not match")
    if generator_metadata["split"] != classifier_metadata["split"]:
        raise ValueError("generator and classifier split provenance do not match")

    rows = load_saved_rows(data_path, classifier_metadata["split"])
    kind_training_tweets = [
        row["tweet"] for _, row in rows["train"] if row["Toxicity"] == "0"
    ]
    gate, deletion_classifier = load_classifiers(classifier_dir)
    settings = generator_metadata["settings"]["deletion"]
    retriever = DeleteRetrieveGenerate(deletion_classifier, toxic_label=1)
    retriever.fit_retrieval(kind_training_tweets, **settings)

    best_dir = generator_dir / "best"
    tokenizer = AutoTokenizer.from_pretrained(best_dir)
    generator = AutoModelForCausalLM.from_pretrained(best_dir)
    if generator.config.model_type != "openai-gpt":
        raise ValueError("loaded checkpoint is not OpenAI GPT (GPT-1)")
    context_limit = min(
        generator_metadata["settings"]["effective_context_limit"],
        generator.config.n_positions,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    generator.to(device)
    generator.eval()
    return StyleTransferPipeline(
        gate, retriever, generator, tokenizer, device=device,
        context_limit=context_limit, deletion_settings=settings,
        retrieval_n=retrieval_n, num_beams=num_beams, max_new_tokens=max_new_tokens,
        min_content_overlap=min_content_overlap,
    )
