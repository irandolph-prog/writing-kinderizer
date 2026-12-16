# del_ret_gen.py
# Implements a class for Delete-Retrieve-Generate Text Style Transfer on toxic English text.
# @inproceedings{sudhakar2019transforming,
#   title={``Transforming'' Delete, Retrieve, Generate Approach for Controlled Text Style Transfer},
#   author={Sudhakar, Akhilesh and Upadhyay, Bhargav and Maheswaran, Arjun},
#   booktitle={Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing and the 9th International Joint Conference on Natural Language Processing (EMNLP-IJCNLP)},
#   pages={3269--3279},
#   year={2019},
#   publisher={Association for Computational Linguistics},
#   url={https://aclanthology.org}
# }

import math
import re
from collections import Counter, defaultdict
from collections.abc import Iterable
from typing import NamedTuple

from gst.text_constraints import protected_word_positions, _WORD_PATTERN


class RetrievalMatch(NamedTuple):
    tweet: str
    skeleton: str
    attributes: tuple[str, ...]


def score_toxicity(texts, classifier, toxic_label):
    """Return the classifier's probability for the explicitly selected toxic label."""
    is_single_text = isinstance(texts, str)
    if is_single_text:
        texts = [texts]
    elif not isinstance(texts, Iterable):
        raise TypeError("texts must be a string or an iterable of strings")
    else:
        texts = list(texts)

    if any(not isinstance(text, str) for text in texts):
        raise TypeError("every text must be a string")
    if isinstance(toxic_label, bool) or toxic_label not in (0, 1):
        raise ValueError("toxic_label must be 0 or 1")
    if not texts:
        return []

    probabilities = classifier.predict_proba(texts)
    if len(probabilities) != len(texts):
        raise ValueError("classifier returned a different number of predictions")

    scores = []
    for row in probabilities:
        if len(row) != 2:
            raise ValueError("classifier must return two class probabilities")
        score = float(row[toxic_label])
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError("classifier returned an invalid probability")
        scores.append(score)

    return scores[0] if is_single_text else scores


class DeleteRetrieveGenerate:
    """
    A class implementing the Delete-Retrieve-Generate approach for controlled text style transfer on toxic English text.

    The classifier must expose ``predict_proba`` and be trained already.
    """

    def __init__(self, toxicity_model, toxic_label):
        self.toxicity_model = toxicity_model
        self.toxic_label = toxic_label
        if isinstance(toxic_label, bool) or toxic_label not in (0, 1):
            raise ValueError("toxic_label must be 0 or 1")
        self._retrieval_index = None

    def score_toxicity(self, texts):
        """Score one text or a sequence of texts using the configured toxic label."""
        return score_toxicity(texts, self.toxicity_model, self.toxic_label)

    @staticmethod
    def _remove_word_span(text, start, end):
        """Remove a span and its nearby whitespace, then tidy orphaned punctuation."""
        if end < len(text) and text[end].isspace():
            while end < len(text) and text[end].isspace():
                end += 1
        else:
            while start > 0 and text[start - 1].isspace():
                start -= 1

        separator = " " if start and end < len(text) else ""
        candidate = text[:start] + separator + text[end:]
        candidate = re.sub(r"[ \t]+", " ", candidate).strip()
        candidate = re.sub(r"\s+([,.;!?])", r"\1", candidate)
        candidate = re.sub(r"(^|[\s([{])[,.;!?]+(?=\s|$)", r"\1", candidate)
        candidate = re.sub(r"([([{])\s*([)\]}])", " ", candidate)
        candidate = re.sub(r"[ \t]+", " ", candidate).strip()
        if not _WORD_PATTERN.search(candidate):
            return ""
        return candidate.strip()

    def delete_toks(
        self,
        text,
        max_deletions=3,
        threshold=0.5,
        min_gain=0.02,
        max_span_tokens=3,
    ):
        """
        Iteratively remove the word or short phrase that most reduces toxicity.

        ``min_gain`` is the minimum toxicity-score reduction per removed word.
        """
        skeleton, _ = self._delete_toks(
            text, self.toxic_label, max_deletions, threshold, min_gain, max_span_tokens
        )
        return skeleton

    def delete_toks_with_attributes(
        self,
        text,
        max_deletions=3,
        threshold=0.5,
        min_gain=0.02,
        max_span_tokens=3,
    ):
        """Return a deletion skeleton and attributes without removing protected content."""
        return self._delete_toks(
            text, self.toxic_label, max_deletions, threshold, min_gain,
            max_span_tokens, protect_content=True,
        )

    def _delete_toks(
        self, text, label, max_deletions, threshold, min_gain, max_span_tokens,
        protect_content=False,
    ):
        """Return the remaining text and removed phrases in their original order."""
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        if (
            not isinstance(max_deletions, int)
            or isinstance(max_deletions, bool)
            or max_deletions < 0
        ):
            raise ValueError("max_deletions must be a nonnegative integer")
        if (
            not isinstance(max_span_tokens, int)
            or isinstance(max_span_tokens, bool)
            or max_span_tokens <= 0
        ):
            raise ValueError("max_span_tokens must be a positive integer")
        if not math.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError("threshold must be between 0 and 1")
        if not math.isfinite(min_gain) or not 0 <= min_gain <= 1:
            raise ValueError("min_gain must be between 0 and 1")

        current_text = text
        removed_count = 0
        original_spans = list(_WORD_PATTERN.finditer(text))
        positions = list(range(len(original_spans)))
        protected = protected_word_positions(text) if protect_content else set()
        removed = []
        while removed_count < max_deletions:
            current_score = score_toxicity(current_text, self.toxicity_model, label)
            if current_score <= threshold:
                break

            spans = list(_WORD_PATTERN.finditer(current_text))
            remaining_budget = max_deletions - removed_count
            candidates = []
            candidate_sizes = []
            candidate_starts = []
            for start_index in range(len(spans)):
                for size in range(
                    1,
                    min(max_span_tokens, remaining_budget, len(spans) - start_index)
                    + 1,
                ):
                    if any(
                        position in protected
                        for position in positions[start_index:start_index + size]
                    ):
                        continue
                    if size > 1 and not current_text[
                        spans[start_index + size - 2].end():
                        spans[start_index + size - 1].start()
                    ].isspace():
                        break
                    candidate = self._remove_word_span(
                        current_text,
                        spans[start_index].start(),
                        spans[start_index + size - 1].end(),
                    )
                    if candidate != current_text:
                        candidates.append(candidate)
                        candidate_sizes.append(size)
                        candidate_starts.append(start_index)

            if not candidates:
                break

            candidate_scores = score_toxicity(candidates, self.toxicity_model, label)
            best_index = max(
                range(len(candidates)),
                key=lambda index: (
                    (current_score - candidate_scores[index])
                    / candidate_sizes[index],
                    -candidate_sizes[index],
                    -index,
                ),
            )
            gain_per_word = (
                current_score - candidate_scores[best_index]
            ) / candidate_sizes[best_index]
            if gain_per_word <= min_gain:
                break

            start_index = candidate_starts[best_index]
            size = candidate_sizes[best_index]
            selected = positions[start_index:start_index + size]
            group_start = previous = selected[0]
            for position in selected[1:]:
                if (
                    position == previous + 1
                    and text[original_spans[previous].end():original_spans[position].start()].isspace()
                ):
                    previous = position
                    continue
                removed.append((
                    group_start,
                    text[original_spans[group_start].start():original_spans[previous].end()],
                ))
                group_start = previous = position
            removed.append((
                group_start,
                text[original_spans[group_start].start():original_spans[previous].end()],
            ))
            del positions[start_index:start_index + size]
            current_text = candidates[best_index]
            removed_count += size

        return current_text, tuple(phrase for _, phrase in sorted(removed))

    def fit_retrieval(
        self, candidates, *, max_deletions=3, threshold=0.5, min_gain=0.02,
        max_span_tokens=3,
    ):
        """Extract kind attributes and index remaining content from trusted kind tweets."""
        if isinstance(candidates, str) or not isinstance(candidates, Iterable):
            raise TypeError("candidates must be an iterable of strings")
        candidates = list(candidates)
        if not candidates:
            raise ValueError("at least one candidate is required")
        if any(not isinstance(text, str) for text in candidates):
            raise TypeError("every candidate must be a string")
        if any(not _WORD_PATTERN.search(text) for text in candidates):
            raise ValueError("every candidate must contain a word token")
        matches = []
        counts = []
        for text in candidates:
            skeleton, attributes = self._delete_toks(
                text, 1 - self.toxic_label, max_deletions, threshold, min_gain,
                max_span_tokens, protect_content=True,
            )
            count = Counter(
                match.group().casefold() for match in _WORD_PATTERN.finditer(skeleton)
            )
            if count:
                matches.append(RetrievalMatch(text, skeleton, attributes))
                counts.append(count)
        if not matches:
            raise ValueError("no candidates have word tokens after attribute extraction")
        document_frequency = Counter(token for count in counts for token in count)
        idf = {
            token: math.log((1 + len(matches)) / (1 + frequency)) + 1
            for token, frequency in document_frequency.items()
        }
        postings = defaultdict(list)
        for index, count in enumerate(counts):
            weights = {token: frequency * idf[token] for token, frequency in count.items()}
            norm = math.sqrt(sum(weight * weight for weight in weights.values()))
            for token, weight in weights.items():
                postings[token].append((index, weight / norm))
        self._retrieval_index = (matches, idf, dict(postings))
        return self

    def retrieve_candidate(self, skeleton, n=1):
        """Return up to n content matches and their extracted kind attributes.

        Only candidates sharing a word token are returned; ties preserve input order.
        """
        if not isinstance(skeleton, str):
            raise TypeError("skeleton must be a string")
        if not isinstance(n, int) or isinstance(n, bool) or n <= 0:
            raise ValueError("n must be a positive integer")
        if self._retrieval_index is None:
            raise ValueError("fit_retrieval must be called before retrieval")
        matches, idf, postings = self._retrieval_index
        counts = Counter(match.group().casefold() for match in _WORD_PATTERN.finditer(skeleton))
        scores = defaultdict(float)
        for token, frequency in counts.items():
            if token in idf:
                weight = frequency * idf[token]
                for index, candidate_weight in postings[token]:
                    scores[index] += weight * candidate_weight
        return [
            matches[index]
            for index in sorted(scores, key=lambda index: (-scores[index], index))[:n]
        ]

    def generate_kind(self, skeletonn, candidate):
        """
        Generates a kind version of the text based on the given skeleton and candidate.
        """

        # TODO: Implement the generation logic to produce a kind version of the text.
        return None



def main():
    import sys
    from pathlib import Path

    repository_root = str(Path(__file__).resolve().parents[1])
    if repository_root not in sys.path:
        sys.path.insert(0, repository_root)

    from classifiers.nb_kind_class import NaiveBayesKindClassifier

    training_texts = [
        "you are kind and helpful",
        "that was thoughtful and kind",
        "please be kind and helpful",
        "you are vile and awful",
        "that was cruel and hateful",
        "you are awful and cruel",
    ]
    training_labels = [0, 0, 0, 1, 1, 1]
    classifier = NaiveBayesKindClassifier().fit(training_texts, training_labels)
    drg = DeleteRetrieveGenerate(classifier, toxic_label=1)

    text = "that was cruel"
    skeleton = drg.delete_toks(text, max_deletions=2, threshold=0.5)
    print(f"Original: {text}")
    print(f"Before toxicity score: {drg.score_toxicity(text):.3f}")
    print(f"Skeleton: {skeleton}")
    print(f"After toxicity score: {drg.score_toxicity(skeleton):.3f}")


if __name__ == "__main__":
    main()