"""Lightweight safeguards for content-bearing text tokens."""

import re
from collections import Counter
from dataclasses import dataclass

_WORD_PATTERN = re.compile(r"(?:[#@]\w+|(?<!\w)\w+)(?:['’]\w+)*(?!\w)")
_NUMBER_PATTERN = re.compile(r"(?<!\w)[+-]?\d[\d,]*(?:\.\d+)?%?(?!\w)")
_NEGATION_WORDS = {
    "no", "not", "never", "neither", "nor", "nothing", "nobody", "nowhere",
}
_COMMON_CAPITALIZED_STARTS = {
    "a", "an", "and", "as", "at", "because", "but", "for", "from", "he",
    "i", "if", "in", "it", "my", "no", "not", "never", "on", "or", "our",
    "she", "so", "that", "the", "their", "they", "this", "those", "to", "we",
    "when", "while", "with", "you", "your",
}


def _is_entity_token(token):
    if token.startswith("@"):
        return True
    if token.startswith("#"):
        return any(character.isupper() for character in token[1:])
    if len(token) > 1 and token.isupper():
        return True
    return (
        token[0].isupper()
        and token.casefold() not in _COMMON_CAPITALIZED_STARTS
    )


@dataclass(frozen=True)
class ProtectedAnchors:
    entities: tuple[str, ...]
    numbers: tuple[str, ...]
    negations: tuple[str, ...]


def _negation_key(token):
    normalized = token.casefold().replace("’", "'")
    if normalized.endswith("n't") or normalized in {"cannot", "can't"}:
        return "not"
    return normalized if normalized in _NEGATION_WORDS else None


def protected_word_positions(text):
    """Return original token positions that deletion must not remove."""
    protected = set()
    for index, match in enumerate(_WORD_PATTERN.finditer(text)):
        token = match.group()
        if (
            _is_entity_token(token)
            or any(character.isdigit() for character in token)
            or _negation_key(token)
        ):
            protected.add(index)
    return protected


def extract_protected_anchors(text):
    """Extract names/handles, numbers, and negation cues for candidate checks."""
    words = [match.group() for match in _WORD_PATTERN.finditer(text)]
    entities = []
    for token in words:
        if _is_entity_token(token):
            normalized = token.casefold().replace("’", "'")
            entities.append(
                normalized[:-2] if normalized.endswith("'s") else normalized
            )
    numbers = [
        match.group().replace(",", "").casefold()
        for match in _NUMBER_PATTERN.finditer(text)
    ]
    negations = [
        key for token in words
        if (key := _negation_key(token)) is not None
    ]
    return ProtectedAnchors(
        entities=tuple(dict.fromkeys(entities)),
        numbers=tuple(numbers),
        negations=tuple(negations),
    )


def missing_anchors(source, candidate):
    """Return the source anchors absent from a candidate."""
    source_anchors = extract_protected_anchors(source)
    candidate_anchors = extract_protected_anchors(candidate)
    candidate_entities = set(candidate_anchors.entities)
    candidate_numbers = Counter(candidate_anchors.numbers)
    source_numbers = Counter(source_anchors.numbers)
    candidate_negations = Counter(candidate_anchors.negations)
    source_negations = Counter(source_anchors.negations)
    missing = []
    if absent := [item for item in source_anchors.entities if item not in candidate_entities]:
        missing.append("entities:" + ",".join(absent))
    if any(candidate_numbers[item] < count for item, count in source_numbers.items()):
        absent = [
            item for item, count in source_numbers.items()
            for _ in range(max(0, count - candidate_numbers[item]))
        ]
        missing.append("numbers:" + ",".join(absent))
    if any(candidate_negations[item] < count for item, count in source_negations.items()):
        missing.append("negation")
    return tuple(missing)
