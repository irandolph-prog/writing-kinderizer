import csv
import hashlib
import io
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import NamedTuple


TRAIN_FRACTION = 0.8
DEFAULT_PATH = "data/raw/toxic-tweets.csv"


class DatasetSplits(NamedTuple):
    train: list[dict[str, str]]
    validation: list[dict[str, str]]
    test: list[dict[str, str]]
    provenance: dict


def _read_groups(path):
    source = Path(path)
    data = source.read_bytes()
    reader = csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline=""))
    if reader.fieldnames is None or not {"Toxicity", "tweet"} <= set(reader.fieldnames):
        raise ValueError("CSV must have Toxicity and tweet columns")

    groups = {}
    for index, row in enumerate(reader):
        text = row.get("tweet")
        label = row.get("Toxicity")
        if None in row or not isinstance(text, str) or not text.strip():
            raise ValueError(f"row {index + 2} must contain a nonempty tweet")
        if label not in ("0", "1"):
            raise ValueError(f"row {index + 2} must have Toxicity 0 or 1")
        key = " ".join(text.split()).casefold()
        if key in groups and groups[key]["label"] != label:
            raise ValueError(f"conflicting labels for duplicate tweet at row {index + 2}")
        if key not in groups:
            groups[key] = {"label": label, "rows": []}
        groups[key]["rows"].append((index, row))

    if not groups:
        raise ValueError("CSV must contain at least one tweet")
    return list(groups.values()), hashlib.sha256(data).hexdigest()


def _split(path, rand, fractions, *, require_stratification=False):
    if any(
        isinstance(value, bool) or not isinstance(value, (int, float))
        or not math.isfinite(value) or value < 0 or value >= 1
        for value in fractions[:-1]
    ) or not 0 < fractions[-1] < 1:
        raise ValueError("fractions must be nonnegative and leave a nonempty test fraction")
    if fractions[0] <= 0:
        raise ValueError("train_fraction must be greater than zero")

    groups, source_sha256 = _read_groups(path)
    groups_by_class = defaultdict(list)
    for group in groups:
        groups_by_class[group["label"]].append(group["rows"])

    rng = random.Random(rand)
    partitions = [[] for _ in fractions]
    active = [index for index, fraction in enumerate(fractions) if fraction > 0]
    if require_stratification and (
        set(groups_by_class) != {"0", "1"}
        or any(len(groups) < len(active) for groups in groups_by_class.values())
    ):
        raise ValueError("each class must have at least one distinct tweet per split")
    class_counts = {}
    for label, class_groups in sorted(groups_by_class.items()):
        rng.shuffle(class_groups)
        class_groups.sort(key=len, reverse=True)
        total = sum(len(group) for group in class_groups)
        targets = [total * fraction for fraction in fractions]
        if len(fractions) == 2:
            targets[0] = int(targets[0])
            targets[1] = total - targets[0]
        counts = [0] * len(fractions)
        for group_index, group in enumerate(class_groups):
            empty = [index for index in active if counts[index] == 0]
            remaining = len(class_groups) - group_index
            choices = empty if remaining == len(empty) else active
            destination = max(choices, key=lambda index: targets[index] - counts[index])
            partitions[destination].extend(group)
            counts[destination] += len(group)
        class_counts[label] = counts

    for partition in partitions:
        rng.shuffle(partition)
    return partitions, source_sha256, class_counts

def split_tweets(path=DEFAULT_PATH, rand=25, train_fraction=TRAIN_FRACTION):
    """Return duplicate-safe train and test rows, stratified approximately by class."""
    _validate_fraction(train_fraction, "train_fraction")
    partitions, _, class_counts = _split(path, rand, (train_fraction, 1 - train_fraction))
    for label, (train_count, test_count) in class_counts.items():
        total = train_count + test_count
        print(f"Class {label}: train {train_count}/{total} "
              f"({train_count / total:.2%}), test {test_count}/{total} "
              f"({test_count / total:.2%})")
    return tuple([row for _, row in partition] for partition in partitions)


def _validate_fraction(value, name):
    if (
        isinstance(value, bool) or not isinstance(value, (int, float))
        or not math.isfinite(value) or not 0 < value < 1
    ):
        raise ValueError(f"{name} must be a finite number between 0 and 1")


def split_tweets_three_way(
    path=DEFAULT_PATH, rand=25, train_fraction=TRAIN_FRACTION,
    validation_fraction=0.1, *, manifest_path=None,
):
    """Return train, validation, test, and reproducibility provenance.

    If manifest_path is supplied, write the provenance as a new JSON file.
    Row indices are zero-based data-row positions in the original CSV.
    """
    _validate_fraction(train_fraction, "train_fraction")
    _validate_fraction(validation_fraction, "validation_fraction")
    if isinstance(rand, bool) or not isinstance(rand, int):
        raise ValueError("rand must be an integer")
    fractions = (train_fraction, validation_fraction, 1 - train_fraction - validation_fraction)
    partitions, source_sha256, class_counts = _split(
        path, rand, fractions, require_stratification=True
    )
    names = ("train", "validation", "test")
    provenance = {
        "version": 1,
        "source": str(Path(path)),
        "source_sha256": source_sha256,
        "seed": rand,
        "fractions": dict(zip(names, fractions)),
        "duplicate_key": "casefolded whitespace-normalized tweet",
        "row_indices": {
            name: [index for index, _ in partition]
            for name, partition in zip(names, partitions)
        },
        "class_counts": {
            label: dict(zip(names, counts)) for label, counts in class_counts.items()
        },
    }
    if manifest_path is not None:
        with Path(manifest_path).open("x", encoding="utf-8") as manifest:
            json.dump(provenance, manifest, indent=2)
            manifest.write("\n")
    rows = [[row for _, row in partition] for partition in partitions]
    return DatasetSplits(*rows, provenance)
