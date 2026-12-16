"""Train and persist the gate and deletion classifiers on the training split."""

import argparse
import csv
import hashlib
import io
import json
import math
import platform
from collections import Counter
from importlib.metadata import version
from numbers import Integral
from pathlib import Path

import numpy as np

from classifiers.bayesian_nb_kind_class import BayesianNaiveBayesKindClassifier
from classifiers.nb_kind_class import NaiveBayesKindClassifier
from train_split import DEFAULT_PATH, split_tweets_three_way


DEFAULT_PARALLEL_PATH = "data/raw/paradetox.tsv"
PARADETOX_REPOSITORY = "https://github.com/s-nlp/paradetox"
PARADETOX_REVISION = "d97b17d0813539cf05c74f9cdb5e66372704ca57"
PARADETOX_DATA_URL = (
    "https://raw.githubusercontent.com/s-nlp/paradetox/"
    f"{PARADETOX_REVISION}/paradetox/paradetox.tsv"
)
PARADETOX_SHA256 = "6e5e80def7deaf4a3410f7de6c638c13f100ce5ece09ee84a47f6f14ab69a0cd"
PARADETOX_COLUMNS = ("toxic", "neutral1", "neutral2", "neutral3")


def classify_original(gate, text):
    """Return the BNB decision for the original tweet: 0 kind, 1 unkind."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("text must be a nonempty string")
    predictions = gate.predict([text])
    if (
        len(predictions) != 1
        or isinstance(predictions[0], bool)
        or not isinstance(predictions[0], Integral)
        or predictions[0] not in (0, 1)
    ):
        raise ValueError("gate must return one binary prediction")
    return int(predictions[0])


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_parallel_messages(data_path):
    """Flatten each toxic source and each nonempty neutral rewrite into labeled messages."""
    data_path = Path(data_path)
    data = data_path.read_bytes()
    source_hash = hashlib.sha256(data).hexdigest()
    reader = csv.DictReader(
        io.StringIO(data.decode("utf-8-sig"), newline=""), delimiter="\t"
    )
    if (reader.fieldnames is None or len(reader.fieldnames) != len(PARADETOX_COLUMNS)
            or set(reader.fieldnames) != set(PARADETOX_COLUMNS)):
        raise ValueError(f"parallel TSV must contain columns {PARADETOX_COLUMNS!r}")

    texts, labels = [], []
    source_rows = 0
    label_counts = {0: 0, 1: 0}
    for row_index, row in enumerate(reader):
        if None in row or any(not isinstance(row.get(name), str) for name in PARADETOX_COLUMNS):
            raise ValueError(f"row {row_index + 2} must contain exactly four TSV fields")
        toxic = row["toxic"].strip()
        if not toxic:
            raise ValueError(f"row {row_index + 2} has an empty toxic message")
        source_rows += 1
        texts.append(toxic)
        labels.append(1)
        label_counts[1] += 1
        for column in PARADETOX_COLUMNS[1:]:
            neutral = row[column].strip()
            if neutral:
                texts.append(neutral)
                labels.append(0)
                label_counts[0] += 1
    if not source_rows:
        raise ValueError("parallel TSV contains no source messages")

    is_pinned_release = source_hash == PARADETOX_SHA256
    provenance = {
        "source": str(data_path),
        "source_sha256": source_hash,
        "upstream_repository": PARADETOX_REPOSITORY if is_pinned_release else None,
        "upstream_revision": PARADETOX_REVISION if is_pinned_release else None,
        "upstream_url": PARADETOX_DATA_URL if is_pinned_release else None,
        "columns": list(PARADETOX_COLUMNS),
        "source_rows": source_rows,
        "messages": {
            "kind": label_counts[0],
            "unkind": label_counts[1],
            "total": len(texts),
        },
        "label_mapping": {"toxic": 1, "neutral": 0},
    }
    return texts, labels, provenance


def _save_deletion_model(model, path):
    payload = {
        "alpha": model.alpha,
        "counts": {str(label): dict(model._counts[label]) for label in (0, 1)},
        "log_priors": [model._log_priors[label] for label in (0, 1)],
        "denominators": [model._denominators[label] for label in (0, 1)],
    }
    with path.open("x", encoding="utf-8") as output:
        json.dump(payload, output, sort_keys=True, allow_nan=False)
        output.write("\n")


def _load_deletion_model(path):
    with path.open(encoding="utf-8") as source:
        payload = json.load(source)
    model = NaiveBayesKindClassifier(alpha=payload["alpha"])
    counts = {label: Counter(payload["counts"][str(label)]) for label in (0, 1)}
    for words in counts.values():
        if any(not isinstance(word, str) or not isinstance(count, int)
               or isinstance(count, bool) or count <= 0
               for word, count in words.items()):
            raise ValueError("invalid deletion classifier token counts")
    priors = payload["log_priors"]
    denominators = payload["denominators"]
    vocabulary = set(counts[0]) | set(counts[1])
    if len(priors) != 2 or len(denominators) != 2:
        raise ValueError("invalid deletion classifier parameters")
    for label in (0, 1):
        expected = sum(counts[label].values()) + model.alpha * len(vocabulary)
        if (not math.isfinite(priors[label]) or not math.isfinite(denominators[label])
                or not math.isclose(denominators[label], expected)):
            raise ValueError("invalid deletion classifier parameters")
    model._counts = counts
    model._vocabulary = vocabulary
    model._log_priors = dict(enumerate(priors))
    model._denominators = dict(enumerate(denominators))
    model._fitted = True
    return model


def _save_gate(model, path):
    vocabulary = sorted(model._vocabulary, key=model._vocabulary.get)
    words = model._word_probability_samples
    if words is None:
        words = np.empty((model.n_samples, 2, 0), dtype=float)
    with path.open("xb") as output:
        np.savez(
            output,
            vocabulary=np.asarray(vocabulary, dtype=str),
            class_probabilities=model._class_probability_samples,
            word_probabilities=words,
        )


def _load_gate(path, config):
    model = BayesianNaiveBayesKindClassifier(**config)
    with np.load(path, allow_pickle=False) as archive:
        vocabulary = archive["vocabulary"]
        classes = archive["class_probabilities"]
        words = archive["word_probabilities"]
    if (vocabulary.ndim != 1 or vocabulary.dtype.kind != "U"
            or len(set(vocabulary.tolist())) != len(vocabulary)):
        raise ValueError("invalid gate vocabulary")
    if (classes.shape != (model.n_samples, 2)
            or words.shape != (model.n_samples, 2, len(vocabulary))):
        raise ValueError("invalid gate probability shapes")
    for probabilities in (classes, words):
        if (not np.issubdtype(probabilities.dtype, np.number)
                or not np.isfinite(probabilities).all()
                or np.any(probabilities < 0) or np.any(probabilities > 1)):
            raise ValueError("invalid gate probabilities")
    if (not np.allclose(classes.sum(axis=1), 1)
            or (len(vocabulary) and not np.allclose(words.sum(axis=2), 1))):
        raise ValueError("gate probabilities do not sum to one")
    model._vocabulary = {word: index for index, word in enumerate(vocabulary.tolist())}
    model._class_probability_samples = classes
    model._word_probability_samples = words if len(vocabulary) else None
    model._fitted = True
    return model


def train_classifiers(
    data_path, output_dir, *, split_seed=25, train_fraction=0.8,
    validation_fraction=0.1, model_seed=25, draws=32,
    parallel_data_path=DEFAULT_PARALLEL_PATH,
):
    """Fit classifiers on the original training split and flattened ParaDetox messages."""
    if isinstance(model_seed, bool) or not isinstance(model_seed, int) or model_seed < 0:
        raise ValueError("model_seed must be a nonnegative integer")
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f"output directory already exists: {output_dir}")
    splits = split_tweets_three_way(
        data_path, rand=split_seed, train_fraction=train_fraction,
        validation_fraction=validation_fraction,
    )
    texts = [row["tweet"] for row in splits.train]
    labels = [int(row["Toxicity"]) for row in splits.train]
    original_train_count = len(texts)
    parallel_provenance = None
    if parallel_data_path is not None:
        parallel_texts, parallel_labels, parallel_provenance = load_parallel_messages(
            parallel_data_path
        )
        texts.extend(parallel_texts)
        labels.extend(parallel_labels)
    gate = BayesianNaiveBayesKindClassifier(n_samples=draws, random_seed=model_seed)
    deletion = NaiveBayesKindClassifier()
    gate.fit(texts, labels)
    deletion.fit(texts, labels)

    output_dir.mkdir(parents=False, exist_ok=False)
    gate_path = output_dir / "gate.npz"
    deletion_path = output_dir / "deletion.json"
    _save_gate(gate, gate_path)
    _save_deletion_model(deletion, deletion_path)
    metadata = {
        "version": 1,
        "labels": {"kind": 0, "unkind": 1},
        "split": splits.provenance,
        "training_data": {
            "original_training_rows": original_train_count,
            "original_training_sha256": splits.provenance["source_sha256"],
            "paradetox": parallel_provenance,
            "combined_examples": len(texts),
            "combined_label_counts": {
                "kind": labels.count(0),
                "unkind": labels.count(1),
            },
        },
        "gate": {
            "alpha": gate.alpha, "class_alpha": gate.class_alpha,
            "n_samples": gate.n_samples, "random_seed": gate.random_seed,
        },
        "deletion": {"alpha": deletion.alpha},
        "versions": {
            "python": platform.python_version(),
            "numpy": version("numpy"),
            "pymc": version("pymc"),
        },
        "sha256": {
            "gate.npz": _sha256(gate_path),
            "deletion.json": _sha256(deletion_path),
        },
    }
    with (output_dir / "metadata.json").open("x", encoding="utf-8") as output:
        json.dump(metadata, output, indent=2, allow_nan=False)
        output.write("\n")
    return metadata


def load_classifiers(output_dir):
    """Load both models, rejecting incomplete or mismatched artifacts."""
    output_dir = Path(output_dir)
    with (output_dir / "metadata.json").open(encoding="utf-8") as source:
        metadata = json.load(source)
    if metadata["version"] != 1 or metadata["labels"] != {"kind": 0, "unkind": 1}:
        raise ValueError("unsupported classifier artifact metadata")
    for name in ("gate.npz", "deletion.json"):
        if _sha256(output_dir / name) != metadata["sha256"][name]:
            raise ValueError(f"classifier artifact checksum mismatch: {name}")
    gate = _load_gate(output_dir / "gate.npz", metadata["gate"])
    deletion = _load_deletion_model(output_dir / "deletion.json")
    if deletion.alpha != metadata["deletion"]["alpha"]:
        raise ValueError("deletion classifier configuration mismatch")
    return gate, deletion


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=DEFAULT_PATH)
    parser.add_argument("--output-dir", required=True, help="new artifact directory")
    parser.add_argument("--split-seed", type=int, default=25)
    parser.add_argument("--train-fraction", type=float, default=0.8)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--model-seed", type=int, default=25)
    parser.add_argument("--draws", type=int, default=32)
    parser.add_argument("--parallel-data", default=DEFAULT_PARALLEL_PATH)
    args = parser.parse_args(argv)
    metadata = train_classifiers(
        args.data, args.output_dir, split_seed=args.split_seed,
        train_fraction=args.train_fraction, validation_fraction=args.validation_fraction,
        model_seed=args.model_seed, draws=args.draws,
        parallel_data_path=args.parallel_data,
    )
    print(
        f"Saved classifiers trained on "
        f"{metadata['training_data']['original_training_rows']} original tweets and "
        f"{metadata['training_data']['paradetox']['messages']['total']} ParaDetox messages "
        f"to {args.output_dir}"
    )


if __name__ == "__main__":
    main()
