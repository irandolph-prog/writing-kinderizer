"""Fine-tune a guided OpenAI GPT reconstruction model using saved classifier splits."""

import argparse
import json
import math
import platform
import random
from collections import Counter
from dataclasses import dataclass, replace
from importlib.metadata import version
from pathlib import Path

from gst.del_ret_gen import DeleteRetrieveGenerate
from train_split import DEFAULT_PATH, _read_groups


MARKERS = ("[ATTRS]", "[CONT_START]", "[START]", "[EOS]", "[PAD]")
DELETION_DEFAULTS = {
    "max_deletions": 3, "threshold": 0.5, "min_gain": 0.02, "max_span_tokens": 3,
}


@dataclass(frozen=True)
class Example:
    row_index: int
    label: int
    text: str
    skeleton: str
    attributes: tuple[str, ...]


class SequenceTooLongError(ValueError):
    def __init__(self, row_index, required_tokens, max_length):
        self.row_index = row_index
        self.required_tokens = required_tokens
        self.max_length = max_length
        super().__init__(
            f"row {row_index} requires {required_tokens} tokens; limit is {max_length}"
        )


def load_saved_rows(data_path, split, *, include_test=False):
    """Validate the saved partition and return training/validation, optionally test rows."""
    groups, source_hash = _read_groups(data_path)
    if split["version"] != 1 or source_hash != split["source_sha256"]:
        raise ValueError("CSV does not match the saved classifier split")
    partitions = split["row_indices"]
    names = ("train", "validation", "test")
    rows = {index: row for group in groups for index, row in group["rows"]}
    membership = {}
    for name in names:
        indices = partitions[name]
        if not isinstance(indices, list) or not indices:
            raise ValueError(f"saved {name} split must be a nonempty list")
        for index in indices:
            if isinstance(index, bool) or not isinstance(index, int) or index not in rows:
                raise ValueError(f"invalid {name} row index: {index!r}")
            if index in membership:
                raise ValueError(f"row {index} occurs more than once in saved split")
            membership[index] = name
    if set(membership) != set(rows):
        raise ValueError("saved split does not cover the source CSV")
    for group in groups:
        if len({membership[index] for index, _ in group["rows"]}) != 1:
            raise ValueError("duplicate tweets cross saved split boundaries")
    return_names = names if include_test else ("train", "validation")
    return {
        name: [(index, rows[index]) for index in partitions[name]]
        for name in return_names
    }


def extract_examples(rows, classifier, deletion_settings):
    drg = DeleteRetrieveGenerate(classifier, toxic_label=1)
    examples = []
    for index, row in rows:
        text = row["tweet"]
        if any(marker in text for marker in MARKERS):
            raise ValueError(f"row {index} contains a reserved generator marker")
        label = int(row["Toxicity"])
        skeleton, attributes = drg._delete_toks(
            text, label, **deletion_settings
        )
        examples.append(Example(index, label, text, skeleton, attributes))
    return examples


def replace_attributes(examples, seed):
    """Replace floor(5%) each with same/opposite class attributes where possible."""
    rng = random.Random(seed)
    count = len(examples) // 20
    selected = list(range(len(examples)))
    rng.shuffle(selected)
    pools = {label: [] for label in (0, 1)}
    for index, example in enumerate(examples):
        if example.attributes:
            pools[example.label].append(index)
    positions = {index: position for pool in pools.values()
                 for position, index in enumerate(pool)}
    result = list(examples)
    report = {"requested_each": count, "same": 0, "opposite": 0,
              "same_unavailable": 0, "opposite_unavailable": 0,
              "pool_sizes": {str(label): len(pools[label]) for label in (0, 1)}}
    for mode, indices in (("same", selected[:count]),
                          ("opposite", selected[count:2 * count])):
        for index in indices:
            example = examples[index]
            label = example.label if mode == "same" else 1 - example.label
            pool = pools[label]
            exclude = positions.get(index) if label == example.label else None
            available = len(pool) - (exclude is not None)
            if not available:
                report[f"{mode}_unavailable"] += 1
                continue
            choice = rng.randrange(available)
            if exclude is not None and choice >= exclude:
                choice += 1
            result[index] = replace(example, attributes=examples[pool[choice]].attributes)
            report[mode] += 1
    return result, report


def encode_example(example, tokenizer, max_length):
    """Encode the guided prompt and original target without truncation."""
    token_ids = [tokenizer.convert_tokens_to_ids(marker) for marker in MARKERS]
    if len(set(token_ids)) != len(MARKERS) or any(
        token_id is None or token_id == tokenizer.unk_token_id for token_id in token_ids
    ):
        raise ValueError("tokenizer is missing distinct generator markers")
    attrs, content, start, eos, _ = token_ids
    encode = lambda text: tokenizer.encode(text, add_special_tokens=False)
    prompt = ([attrs] + encode(" ".join(example.attributes)) + [content]
              + encode(example.skeleton) + [start])
    target = encode(example.text) + [eos]
    ids = prompt + target
    if len(ids) > max_length:
        raise SequenceTooLongError(example.row_index, len(ids), max_length)
    return {"input_ids": ids, "labels": [-100] * len(prompt) + target}


def encode_examples(examples, tokenizer, max_length, *, split_name,
                    exclude_overlength=False):
    included, encoded, excluded = [], [], []
    for example in examples:
        try:
            encoded.append(encode_example(example, tokenizer, max_length))
            included.append(example)
        except SequenceTooLongError as error:
            if not exclude_overlength:
                raise
            excluded.append({
                "row_index": error.row_index,
                "required_tokens": error.required_tokens,
            })
    if not included:
        raise ValueError(f"no {split_name} examples fit within {max_length} tokens")
    return included, encoded, excluded


def collate_examples(examples, pad_id):
    import torch

    length = max(len(example["input_ids"]) for example in examples)
    ids, masks, labels = [], [], []
    for example in examples:
        size = len(example["input_ids"])
        padding = length - size
        ids.append(example["input_ids"] + [pad_id] * padding)
        masks.append([1] * size + [0] * padding)
        labels.append(example["labels"] + [-100] * padding)
    return {
        "input_ids": torch.tensor(ids, dtype=torch.long),
        "attention_mask": torch.tensor(masks, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
    }


def train_generator(
    data_path, classifier_dir, output_dir, *, model_name="openai-gpt",
    epochs=3, batch_size=4, learning_rate=5e-5, seed=25, max_length=512,
    deletion_settings=None,
):
    import numpy as np
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from gst.classifier_artifacts import _sha256, load_classifiers

    if (isinstance(epochs, bool) or not isinstance(epochs, int) or epochs < 1
            or isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1
            or isinstance(max_length, bool) or not isinstance(max_length, int)
            or not 1 <= max_length <= 512
            or isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**32
            or not math.isfinite(learning_rate) or learning_rate <= 0):
        raise ValueError("invalid training settings")
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f"output directory already exists: {output_dir}")
    classifier_dir = Path(classifier_dir)
    with (classifier_dir / "metadata.json").open(encoding="utf-8") as source:
        classifier_metadata = json.load(source)
    _, classifier = load_classifiers(classifier_dir)
    rows = load_saved_rows(data_path, classifier_metadata["split"], include_test=True)
    settings = dict(DELETION_DEFAULTS if deletion_settings is None else deletion_settings)
    original_train = extract_examples(rows["train"], classifier, settings)
    validation = extract_examples(rows["validation"], classifier, settings)
    test_examples = extract_examples(rows["test"], classifier, settings)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.add_special_tokens({
        "additional_special_tokens": list(MARKERS[:3]),
        "eos_token": MARKERS[3], "pad_token": MARKERS[4],
    })
    model = AutoModelForCausalLM.from_pretrained(model_name)
    if model.config.model_type != "openai-gpt":
        raise ValueError("G-GST requires an OpenAI GPT (GPT-1) checkpoint")
    model.resize_token_embeddings(len(tokenizer))
    model.config.eos_token_id = tokenizer.eos_token_id
    model.config.pad_token_id = tokenizer.pad_token_id
    context_limit = min(max_length, model.config.n_positions)
    train_examples, original_encoded_train, train_excluded = encode_examples(
        original_train, tokenizer, context_limit, split_name="training",
        exclude_overlength=True,
    )
    validation, encoded_validation, validation_excluded = encode_examples(
        validation, tokenizer, context_limit, split_name="validation",
        exclude_overlength=True,
    )
    test_examples, encoded_test, _ = encode_examples(
        test_examples, tokenizer, context_limit, split_name="test"
    )
    train, noise_report = replace_attributes(train_examples, seed)
    original_by_index = {
        example.row_index: encoded for example, encoded in zip(
            train_examples, original_encoded_train
        )
    }
    encoded_train, replacement_fallbacks = [], []
    for original, replaced in zip(train_examples, train):
        try:
            encoded_train.append(encode_example(replaced, tokenizer, context_limit))
        except SequenceTooLongError:
            encoded_train.append(original_by_index[original.row_index])
            replacement_fallbacks.append(original.row_index)
    counts = {
        name: {
            "examples": len(examples),
            "empty_attributes": sum(not example.attributes for example in examples),
            "empty_skeletons": sum(not example.skeleton for example in examples),
            "classes": {str(label): sum(example.label == label for example in examples)
                        for label in (0, 1)},
        }
        for name, examples in (("train", train_examples), ("validation", validation))
    }
    context_filter = {
        "limit_tokens": context_limit,
        "excluded_overlength": {
            "train": train_excluded,
            "validation": validation_excluded,
        },
        "replacement_fallback_row_indices": replacement_fallbacks,
    }
    print(f"Extraction: {json.dumps(counts, sort_keys=True)}")
    print(f"Attribute replacement: {json.dumps(noise_report, sort_keys=True)}")
    print(f"Context filter: {json.dumps(context_filter, sort_keys=True)}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    generator = torch.Generator().manual_seed(seed)
    collate = lambda batch: collate_examples(batch, tokenizer.pad_token_id)
    train_loader = DataLoader(encoded_train, batch_size=batch_size, shuffle=True,
                              generator=generator, collate_fn=collate)
    val_loader = DataLoader(encoded_validation, batch_size=batch_size, shuffle=False,
                            collate_fn=collate)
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
                raise ValueError(f"non-finite training loss in epoch {epoch}")
            loss.backward()
            optimizer.step()
        model.eval()
        total_loss, total_tokens = 0.0, 0
        with torch.no_grad():
            for batch in val_loader:
                batch = {key: value.to(device) for key, value in batch.items()}
                loss = model(**batch).loss
                tokens = (batch["labels"][:, 1:] != -100).sum().item()
                if not torch.isfinite(loss) or not tokens:
                    raise ValueError(f"invalid validation loss in epoch {epoch}")
                total_loss += loss.item() * tokens
                total_tokens += tokens
        validation_loss = total_loss / total_tokens
        history.append({"epoch": epoch, "validation_loss": validation_loss})
        print(f"Epoch {epoch}: validation reconstruction loss {validation_loss:.6f}")
        if validation_loss < best_loss:
            best_loss, best_epoch = validation_loss, epoch
            best_dir = output_dir / "best"
            model.save_pretrained(best_dir, safe_serialization=True)
            tokenizer.save_pretrained(best_dir)
    test_loader = DataLoader(encoded_test, batch_size=batch_size, shuffle=False,
                             collate_fn=collate)
    best_model = AutoModelForCausalLM.from_pretrained(output_dir / "best").to(device)
    best_model.eval()
    test_loss_sum, test_token_count = 0.0, 0
    with torch.no_grad():
        for batch in test_loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            loss = best_model(**batch).loss
            tokens = (batch["labels"][:, 1:] != -100).sum().item()
            if not torch.isfinite(loss) or not tokens:
                raise ValueError("invalid held-out test loss")
            test_loss_sum += loss.item() * tokens
            test_token_count += tokens
    test_evaluation = {
        "examples": len(test_examples),
        "target_tokens": test_token_count,
        "token_weighted_loss": test_loss_sum / test_token_count,
        "classes": {
            str(label): sum(example.label == label for example in test_examples)
            for label in (0, 1)
        },
    }
    metadata = {
        "version": 1,
        "model": model_name,
        "model_revision": getattr(model.config, "_commit_hash", None),
        "settings": {
            "epochs": epochs, "batch_size": batch_size, "learning_rate": learning_rate,
            "seed": seed, "max_length": max_length, "effective_context_limit": context_limit,
            "deletion": settings,
        },
        "classifier_metadata_sha256": _sha256(classifier_dir / "metadata.json"),
        "classifier_sha256": classifier_metadata["sha256"],
        "split": classifier_metadata["split"],
        "extraction": counts,
        "attribute_replacement": noise_report,
        "context_filter": context_filter,
        "best_epoch": best_epoch,
        "best_validation_loss": best_loss,
        "history": history,
        "heldout_test": test_evaluation,
        "versions": {
            "python": platform.python_version(), "numpy": version("numpy"),
            "torch": version("torch"), "transformers": version("transformers"),
        },
    }
    with (output_dir / "metadata.json").open("x", encoding="utf-8") as output:
        json.dump(metadata, output, indent=2, allow_nan=False)
        output.write("\n")
    return metadata


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=DEFAULT_PATH)
    parser.add_argument("--classifier-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model", default="openai-gpt")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--seed", type=int, default=25)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--max-deletions", type=int, default=3)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--min-gain", type=float, default=0.02)
    parser.add_argument("--max-span-tokens", type=int, default=3)
    args = parser.parse_args(argv)
    train_generator(
        args.data, args.classifier_dir, args.output_dir, model_name=args.model,
        epochs=args.epochs, batch_size=args.batch_size, learning_rate=args.learning_rate,
        seed=args.seed, max_length=args.max_length,
        deletion_settings={
            "max_deletions": args.max_deletions, "threshold": args.threshold,
            "min_gain": args.min_gain, "max_span_tokens": args.max_span_tokens,
        },
    )
    print(f"Saved best reconstruction checkpoint to {args.output_dir}/best")


if __name__ == "__main__":
    main()
