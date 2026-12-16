"""Fine-tune a G-GST generator on parallel toxic-to-neutral rewrites."""

import argparse
import csv
import hashlib
import io
import json
import math
import platform
import random
from collections import defaultdict
from importlib.metadata import version
from pathlib import Path

from gst.del_ret_gen import DeleteRetrieveGenerate, score_toxicity
from gst.train_generator import (
    DELETION_DEFAULTS,
    MARKERS,
    Example,
    collate_examples,
    encode_examples,
)


PARALLEL_COLUMNS = ("toxic", "neutral1", "neutral2", "neutral3")


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_parallel_splits(
    data_path, *, seed=25, train_fraction=0.8, validation_fraction=0.1,
):
    """Read parallel TSV rows and split source messages without cross-split leakage."""
    if (isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**32
            or isinstance(train_fraction, bool)
            or not isinstance(train_fraction, (int, float))
            or not math.isfinite(train_fraction) or not 0 < train_fraction < 1
            or isinstance(validation_fraction, bool)
            or not isinstance(validation_fraction, (int, float))
            or not math.isfinite(validation_fraction) or not 0 < validation_fraction < 1
            or train_fraction + validation_fraction >= 1):
        raise ValueError("invalid parallel-data split settings")

    data_path = Path(data_path)
    data = data_path.read_bytes()
    source_hash = hashlib.sha256(data).hexdigest()
    reader = csv.DictReader(
        io.StringIO(data.decode("utf-8-sig"), newline=""), delimiter="\t"
    )
    if (reader.fieldnames is None or len(reader.fieldnames) != len(PARALLEL_COLUMNS)
            or set(reader.fieldnames) != set(PARALLEL_COLUMNS)):
        raise ValueError(f"parallel TSV must contain columns {PARALLEL_COLUMNS!r}")

    grouped = defaultdict(list)
    no_rewrite_indices = []
    for row_index, row in enumerate(reader):
        if None in row or any(not isinstance(row.get(name), str) for name in PARALLEL_COLUMNS):
            raise ValueError(f"row {row_index + 2} must contain exactly four TSV fields")
        source = row["toxic"]
        if not source.strip():
            raise ValueError(f"row {row_index + 2} has an empty toxic source")
        if not any((row[f"neutral{index}"] or "").strip() for index in range(1, 4)):
            no_rewrite_indices.append(row_index)
        key = " ".join(source.split()).casefold()
        grouped[key].append((row_index, row))

    if len(grouped) < 3:
        raise ValueError("parallel data must contain at least three distinct toxic sources")

    names = ("train", "validation", "test")
    fractions = (train_fraction, validation_fraction,
                 1 - train_fraction - validation_fraction)
    groups = list(grouped.values())
    rng = random.Random(seed)
    rng.shuffle(groups)
    groups.sort(key=len, reverse=True)
    targets = [sum(map(len, groups)) * fraction for fraction in fractions]
    partitions = [[] for _ in names]
    counts = [0] * len(names)
    active = list(range(len(names)))
    for group_index, group in enumerate(groups):
        empty = [index for index in active if counts[index] == 0]
        remaining = len(groups) - group_index
        choices = empty if remaining == len(empty) else active
        destination = max(choices, key=lambda index: targets[index] - counts[index])
        partitions[destination].extend(group)
        counts[destination] += len(group)

    for partition in partitions:
        rng.shuffle(partition)
    split = {
        name: partition for name, partition in zip(names, partitions)
    }
    provenance = {
        "version": 1,
        "source": str(data_path),
        "source_sha256": source_hash,
        "seed": seed,
        "fractions": dict(zip(names, fractions)),
        "duplicate_key": "casefolded whitespace-normalized toxic source",
        "row_indices": {
            name: [index for index, _ in split[name]] for name in names
        },
        "source_groups": {
            name: len({
                " ".join(row["toxic"].split()).casefold()
                for _, row in split[name]
            })
            for name in names
        },
        "rewrite_counts": {
            name: sum(
                bool((row[f"neutral{index}"] or "").strip())
                for _, row in split[name] for index in range(1, 4)
            )
            for name in names
        },
        "rows_without_rewrites": no_rewrite_indices,
    }
    return split, provenance


def prepare_parallel_examples(rows, classifier, deletion_settings=None):
    """Use toxic-source skeletons and neutral-target attributes in the inference format."""
    settings = dict(
        DELETION_DEFAULTS if deletion_settings is None else deletion_settings
    )
    deleter = DeleteRetrieveGenerate(classifier, toxic_label=1)
    examples = []
    for row_index, row in rows:
        source = row["toxic"]
        if any(marker in source for marker in MARKERS):
            raise ValueError(f"row {row_index} contains a reserved generator marker")
        skeleton, _ = deleter._delete_toks(source, 1, **settings)
        for rewrite_index in range(1, 4):
            target = row[f"neutral{rewrite_index}"].strip()
            if not target:
                continue
            if any(marker in target for marker in MARKERS):
                raise ValueError(
                    f"row {row_index} neutral{rewrite_index} contains a reserved generator marker"
                )
            _, attributes = deleter._delete_toks(target, 0, **settings)
            examples.append(Example(
                row_index, 1, target, skeleton, tuple(attributes)
            ))
    if not examples:
        raise ValueError("parallel dataset contains no nonempty neutral rewrites")
    return examples


def finetune_parallel_generator(
    parallel_data_path, classifier_dir, base_generator_dir, output_dir, *,
    epochs=3, batch_size=4, learning_rate=1e-5, seed=25, max_length=512,
    train_fraction=0.8, validation_fraction=0.1, deletion_settings=None,
):
    import numpy as np
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from gst.classifier_artifacts import _sha256 as classifier_sha256
    from gst.classifier_artifacts import load_classifiers
    from gst.train_generator import encode_examples

    if (isinstance(epochs, bool) or not isinstance(epochs, int) or epochs < 1
            or isinstance(batch_size, bool) or not isinstance(batch_size, int)
            or batch_size < 1
            or isinstance(max_length, bool) or not isinstance(max_length, int)
            or not 1 <= max_length <= 512
            or isinstance(seed, bool) or not isinstance(seed, int)
            or not 0 <= seed < 2**32
            or isinstance(learning_rate, bool)
            or not isinstance(learning_rate, (int, float))
            or not math.isfinite(learning_rate) or learning_rate <= 0):
        raise ValueError("invalid fine-tuning settings")
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f"output directory already exists: {output_dir}")

    classifier_dir = Path(classifier_dir)
    classifier_metadata_path = classifier_dir / "metadata.json"
    with classifier_metadata_path.open(encoding="utf-8") as source:
        classifier_metadata = json.load(source)
    gate, classifier = load_classifiers(classifier_dir)

    base_generator_dir = Path(base_generator_dir)
    base_metadata_path = base_generator_dir / "metadata.json"
    with base_metadata_path.open(encoding="utf-8") as source:
        base_metadata = json.load(source)
    if base_metadata.get("model") != "openai-gpt":
        raise ValueError("G-GST fine-tuning requires an OpenAI GPT (GPT-1) checkpoint")
    if (base_metadata.get("classifier_metadata_sha256")
            != classifier_sha256(classifier_metadata_path)
            or base_metadata.get("classifier_sha256") != classifier_metadata["sha256"]
            or base_metadata.get("split") != classifier_metadata["split"]):
        raise ValueError("base generator and classifier provenance do not match")
    base_checkpoint = base_generator_dir / "best"
    if not base_checkpoint.is_dir():
        raise FileNotFoundError(f"base generator checkpoint not found: {base_checkpoint}")
    base_weights = base_checkpoint / "model.safetensors"
    if not base_weights.is_file():
        raise FileNotFoundError(f"base generator weights not found: {base_weights}")

    splits, split_provenance = load_parallel_splits(
        parallel_data_path, seed=seed, train_fraction=train_fraction,
        validation_fraction=validation_fraction,
    )
    settings = dict(
        base_metadata["settings"].get("deletion", DELETION_DEFAULTS)
        if deletion_settings is None else deletion_settings
    )
    prepared = {
        name: prepare_parallel_examples(rows, classifier, settings)
        for name, rows in splits.items()
    }
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    tokenizer = AutoTokenizer.from_pretrained(base_checkpoint)
    model = AutoModelForCausalLM.from_pretrained(base_checkpoint)
    if model.config.model_type != "openai-gpt":
        raise ValueError("G-GST requires an OpenAI GPT (GPT-1) checkpoint")
    model.config.eos_token_id = tokenizer.eos_token_id
    model.config.pad_token_id = tokenizer.pad_token_id
    context_limit = min(max_length, model.config.n_positions)
    train_examples, encoded_train, train_excluded = encode_examples(
        prepared["train"], tokenizer, context_limit, split_name="training",
        exclude_overlength=True,
    )
    validation, encoded_validation, validation_excluded = encode_examples(
        prepared["validation"], tokenizer, context_limit, split_name="validation",
        exclude_overlength=True,
    )
    test_examples, encoded_test, test_excluded = encode_examples(
        prepared["test"], tokenizer, context_limit, split_name="test",
        exclude_overlength=True,
    )
    context_filter = {
        "limit_tokens": context_limit,
        "excluded_overlength": {
            "train": train_excluded,
            "validation": validation_excluded,
            "test": test_excluded,
        },
    }
    print(f"Parallel split: {json.dumps(split_provenance, sort_keys=True)}")
    print(f"Context filter: {json.dumps(context_filter, sort_keys=True)}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    generator = torch.Generator().manual_seed(seed)
    collate = lambda batch: collate_examples(batch, tokenizer.pad_token_id)
    train_loader = DataLoader(
        encoded_train, batch_size=batch_size, shuffle=True,
        generator=generator, collate_fn=collate,
    )
    validation_loader = DataLoader(
        encoded_validation, batch_size=batch_size, shuffle=False, collate_fn=collate
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    output_dir.mkdir(parents=False, exist_ok=False)
    best_loss = float("inf")
    best_epoch = None
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        for batch in train_loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            loss = model(**batch).loss
            if not torch.isfinite(loss):
                raise ValueError(f"non-finite fine-tuning loss in epoch {epoch}")
            loss.backward()
            optimizer.step()

        model.eval()
        total_loss, total_tokens = 0.0, 0
        with torch.no_grad():
            for batch in validation_loader:
                batch = {key: value.to(device) for key, value in batch.items()}
                loss = model(**batch).loss
                tokens = (batch["labels"][:, 1:] != -100).sum().item()
                if not torch.isfinite(loss) or not tokens:
                    raise ValueError(f"invalid validation loss in epoch {epoch}")
                total_loss += loss.item() * tokens
                total_tokens += tokens
        validation_loss = total_loss / total_tokens
        history.append({"epoch": epoch, "validation_loss": validation_loss})
        print(f"Epoch {epoch}: parallel validation loss {validation_loss:.6f}")
        if validation_loss < best_loss:
            best_loss, best_epoch = validation_loss, epoch
            best_dir = output_dir / "best"
            model.save_pretrained(best_dir, safe_serialization=True)
            tokenizer.save_pretrained(best_dir)

    test_loader = DataLoader(
        encoded_test, batch_size=batch_size, shuffle=False, collate_fn=collate
    )
    best_model = AutoModelForCausalLM.from_pretrained(output_dir / "best").to(device)
    best_model.eval()
    test_loss_sum, test_token_count = 0.0, 0
    with torch.no_grad():
        for batch in test_loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            loss = best_model(**batch).loss
            tokens = (batch["labels"][:, 1:] != -100).sum().item()
            if not torch.isfinite(loss) or not tokens:
                raise ValueError("invalid held-out parallel test loss")
            test_loss_sum += loss.item() * tokens
            test_token_count += tokens
    test_targets = [example.text for example in test_examples]
    toxicity_scores = score_toxicity(test_targets, gate, toxic_label=1)
    classifier_parallel = classifier_metadata.get(
        "training_data", {}
    ).get("paradetox")
    gate_kind_rate_scope = (
        "in_sample"
        if classifier_parallel
        and classifier_parallel.get("source_sha256") == split_provenance["source_sha256"]
        else "outside_parallel_training_data"
    )
    heldout_test = {
        "source_rows": len(splits["test"]),
        "examples": len(test_examples),
        "target_tokens": test_token_count,
        "token_weighted_loss": test_loss_sum / test_token_count,
        "gate_kind_rate": sum(score <= 0.5 for score in toxicity_scores) / len(toxicity_scores),
        "gate_kind_rate_scope": gate_kind_rate_scope,
    }
    metadata = {
        "version": 1,
        "model": base_metadata["model"],
        "model_revision": getattr(model.config, "_commit_hash", None),
        "settings": {
            **base_metadata["settings"],
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "seed": seed,
            "max_length": max_length,
            "effective_context_limit": context_limit,
            "deletion": settings,
        },
        "classifier_metadata_sha256": classifier_sha256(classifier_metadata_path),
        "classifier_sha256": classifier_metadata["sha256"],
        "split": classifier_metadata["split"],
        "fine_tuning": {
            "method": "parallel-toxic-to-neutral",
            "base_generator_metadata_sha256": _sha256(base_metadata_path),
            "base_checkpoint_sha256": _sha256(base_weights),
            "parallel_data": split_provenance,
            "training_examples": len(train_examples),
            "validation_examples": len(validation),
            "heldout_test": heldout_test,
        },
        "context_filter": context_filter,
        "best_epoch": best_epoch,
        "best_validation_loss": best_loss,
        "history": history,
        "versions": {
            "python": platform.python_version(),
            "numpy": version("numpy"),
            "torch": version("torch"),
            "transformers": version("transformers"),
        },
    }
    with (output_dir / "metadata.json").open("x", encoding="utf-8") as output:
        json.dump(metadata, output, indent=2, allow_nan=False)
        output.write("\n")
    return metadata


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parallel-data", default="data/raw/paradetox.tsv")
    parser.add_argument("--classifier-dir", required=True)
    parser.add_argument("--base-generator-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=25)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--train-fraction", type=float, default=0.8)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--max-deletions", type=int, default=3)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--min-gain", type=float, default=0.02)
    parser.add_argument("--max-span-tokens", type=int, default=3)
    args = parser.parse_args(argv)
    metadata = finetune_parallel_generator(
        args.parallel_data, args.classifier_dir, args.base_generator_dir,
        args.output_dir, epochs=args.epochs, batch_size=args.batch_size,
        learning_rate=args.learning_rate, seed=args.seed, max_length=args.max_length,
        train_fraction=args.train_fraction,
        validation_fraction=args.validation_fraction,
        deletion_settings={
            "max_deletions": args.max_deletions, "threshold": args.threshold,
            "min_gain": args.min_gain, "max_span_tokens": args.max_span_tokens,
        },
    )
    print(
        f"Saved best parallel-rewrite checkpoint to {args.output_dir}/best "
        f"(reference kind-gate rate "
        f"{metadata['fine_tuning']['heldout_test']['gate_kind_rate']:.3f}, "
        f"{metadata['fine_tuning']['heldout_test']['gate_kind_rate_scope']})"
    )


if __name__ == "__main__":
    main()
