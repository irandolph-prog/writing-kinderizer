"""Evaluate gate errors and prepare a blind human-rating sheet."""

import csv
import random
from pathlib import Path


def evaluate_rows(rows, pipeline):
    """Run the full pipeline and summarize gate and rewrite/abstention outcomes."""
    records = []
    confusion = {"0": {"0": 0, "1": 0}, "1": {"0": 0, "1": 0}}
    kind_count = unkind_count = kind_passthrough = 0
    unkind_rewritten = unkind_abstained = unkind_passthrough = 0
    for fallback_index, item in enumerate(rows):
        if (
            isinstance(item, tuple)
            and len(item) == 2
            and isinstance(item[1], dict)
        ):
            row_index, row = item
        else:
            row_index, row = fallback_index, item
        if not isinstance(row, dict):
            raise TypeError("each evaluation row must be a mapping")
        raw_label = row.get("Toxicity")
        if isinstance(raw_label, bool) or raw_label not in (0, 1, "0", "1"):
            raise ValueError("Toxicity labels must be 0 (kind) or 1 (unkind)")
        label = int(raw_label)
        original = row.get("tweet")
        if not isinstance(original, str) or not original.strip():
            raise ValueError(f"row {row_index} must contain a nonempty tweet")

        result = pipeline.transfer(original)
        predicted = 0 if result.status == "passed_through" else 1
        confusion[str(label)][str(predicted)] += 1
        if label == 0:
            kind_count += 1
            kind_passthrough += result.status == "passed_through"
        else:
            unkind_count += 1
            unkind_rewritten += result.status == "rewritten"
            unkind_abstained += result.status == "no_rewrite"
            unkind_passthrough += result.status == "passed_through"
        records.append({
            "row_index": row_index,
            "label": label,
            "predicted_label": predicted,
            "original": original,
            "output": result.text,
            "status": result.status,
            "reason": result.reason,
        })

    total = kind_count + unkind_count
    correct = sum(confusion[str(label)][str(label)] for label in (0, 1))
    return {
        "examples": total,
        "gate_accuracy": correct / total if total else None,
        "gate_confusion": confusion,
        "kind_passthrough_rate": kind_passthrough / kind_count if kind_count else None,
        "unkind_rewrite_rate": unkind_rewritten / unkind_count if unkind_count else None,
        "unkind_abstention_rate": unkind_abstained / unkind_count if unkind_count else None,
        "unkind_gate_passthrough_rate": (
            unkind_passthrough / unkind_count if unkind_count else None
        ),
    }, records


def write_review_sheet(records, path, *, seed=25):
    """Write shuffled source/output pairs without model scores or pipeline statuses."""
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    records = list(records)
    if any(not isinstance(record, dict) for record in records) or any(
        not isinstance(record.get("original"), str)
        or not isinstance(record.get("output"), str)
        for record in records
    ):
        raise ValueError("each record must contain original and output strings")
    shuffled = list(enumerate(records))
    random.Random(seed).shuffle(shuffled)
    path = Path(path)
    mapping = {}
    with path.open("x", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(
            output,
            fieldnames=(
                "review_id",
                "original",
                "candidate",
                "kindness_1_to_5",
                "meaning_preservation_1_to_5",
                "fluency_1_to_5",
                "comments",
            ),
        )
        writer.writeheader()
        for ordinal, (record_index, record) in enumerate(shuffled, start=1):
            review_id = f"R{ordinal:06d}"
            writer.writerow({
                "review_id": review_id,
                "original": record["original"],
                "candidate": record["output"],
                "kindness_1_to_5": "",
                "meaning_preservation_1_to_5": "",
                "fluency_1_to_5": "",
                "comments": "",
            })
            mapping[review_id] = record.get("row_index", record_index)
    return mapping
