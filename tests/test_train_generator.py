import csv
import importlib.util
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from gst.train_generator import (
    DELETION_DEFAULTS,
    MARKERS,
    Example,
    encode_example,
    encode_examples,
    extract_examples,
    load_saved_rows,
    replace_attributes,
)
from train_split import split_tweets_three_way


HAS_TRAINING_DEPS = all(
    importlib.util.find_spec(name) is not None
    for name in ("numpy", "pymc", "torch", "transformers", "tokenizers")
)
HAS_TOKENIZER_DEPS = all(
    importlib.util.find_spec(name) is not None for name in ("transformers", "tokenizers")
)


def make_tokenizer(checkpoint):
    from transformers import OpenAIGPTTokenizerFast

    chars = "abcdefghijklmnopqrstuvwxyz0123456789"
    vocab = {"<unk>": 0}
    for char in chars:
        vocab[char] = len(vocab)
        vocab[char + "</w>"] = len(vocab)
    (checkpoint / "vocab.json").write_text(json.dumps(vocab), encoding="utf-8")
    (checkpoint / "merges.txt").write_text("#version: 0.2\n", encoding="utf-8")
    return OpenAIGPTTokenizerFast(
        vocab_file=str(checkpoint / "vocab.json"),
        merges_file=str(checkpoint / "merges.txt"), unk_token="<unk>",
    )


class FakeTokenizer:
    unk_token_id = 0

    def __init__(self):
        self.vocab = {marker: index + 1 for index, marker in enumerate(MARKERS)}

    def convert_tokens_to_ids(self, token):
        return self.vocab.get(token, self.unk_token_id)

    def encode(self, text, add_special_tokens=False):
        self.assert_no_special = not add_special_tokens
        return [100 + len(word) for word in text.split()]


class GeneratorPreparationTests(unittest.TestCase):
    def test_format_masks_prompt_and_includes_eos(self):
        example = Example(7, 1, "original text", "content", ("good", "kind words"))
        tokenizer = FakeTokenizer()
        encoded = encode_example(example, tokenizer, 12)
        self.assertEqual(encoded["input_ids"], [1, 104, 104, 105, 2, 107, 3, 108, 104, 4])
        self.assertEqual(encoded["labels"], [-100] * 7 + [108, 104, 4])
        self.assertTrue(tokenizer.assert_no_special)
        with self.assertRaisesRegex(ValueError, "row 7 requires 10 tokens"):
            encode_example(example, tokenizer, 9)

    def test_empty_parts_and_missing_marker(self):
        tokenizer = FakeTokenizer()
        encoded = encode_example(Example(0, 0, "a", "", ()), tokenizer, 5)
        self.assertEqual(encoded["input_ids"], [1, 2, 3, 101, 4])
        self.assertEqual(encoded["labels"], [-100, -100, -100, 101, 4])
        del tokenizer.vocab["[START]"]
        with self.assertRaisesRegex(ValueError, "missing distinct"):
            encode_example(Example(0, 0, "a", "", ()), tokenizer, 5)

    def test_overlength_examples_are_explicitly_excluded_or_rejected(self):
        examples = [
            Example(0, 0, "a", "", ()),
            Example(8, 1, "a b c d", "", ()),
        ]
        included, encoded, excluded = encode_examples(
            examples, FakeTokenizer(), 5, split_name="training",
            exclude_overlength=True,
        )
        self.assertEqual([example.row_index for example in included], [0])
        self.assertEqual(len(encoded), 1)
        self.assertEqual(excluded, [{"row_index": 8, "required_tokens": 8}])
        with self.assertRaisesRegex(ValueError, "row 8 requires 8 tokens"):
            encode_examples([examples[1]], FakeTokenizer(), 5, split_name="test")
        with self.assertRaisesRegex(ValueError, "no training examples fit"):
            encode_examples([examples[1]], FakeTokenizer(), 5, split_name="training",
                            exclude_overlength=True)

    def test_replacements_are_seeded_disjoint_and_preserve_targets(self):
        examples = [
            Example(i, i % 2, f"text {i}", f"skeleton {i}", (f"{i}",))
            for i in range(100)
        ]
        result, report = replace_attributes(examples, 41)
        self.assertEqual((result, report), replace_attributes(examples, 41))
        self.assertEqual((report["same"], report["opposite"]), (5, 5))
        self.assertEqual((report["same_unavailable"], report["opposite_unavailable"]), (0, 0))
        changes = [i for i in range(100) if result[i].attributes != examples[i].attributes]
        self.assertEqual(len(changes), 10)
        self.assertEqual(sum(int(result[i].attributes[0]) % 2 == i % 2 for i in changes), 5)
        for before, after in zip(examples, result):
            self.assertEqual((before.text, before.label, before.skeleton),
                             (after.text, after.label, after.skeleton))

    def test_empty_pools_and_small_dataset_are_reported(self):
        examples = [Example(i, i % 2, str(i), "", ()) for i in range(40)]
        result, report = replace_attributes(examples, 2)
        self.assertEqual(result, examples)
        self.assertEqual(report["requested_each"], 2)
        self.assertEqual((report["same_unavailable"], report["opposite_unavailable"]), (2, 2))
        _, small = replace_attributes(examples[:19], 2)
        self.assertEqual(small["requested_each"], 0)
        only_one = [Example(i, 0, str(i), "", ("one",) if i == 0 else ())
                    for i in range(40)]
        _, singleton = replace_attributes(only_one, 4)
        self.assertEqual(singleton["opposite_unavailable"], 2)

    def test_extraction_passes_both_labels_and_rejects_reserved_markers(self):
        rows = [(0, {"tweet": "kind", "Toxicity": "0"}),
                (1, {"tweet": "mean", "Toxicity": "1"})]
        with patch("gst.train_generator.DeleteRetrieveGenerate._delete_toks",
                   return_value=("", ("attribute",))) as delete:
            result = extract_examples(rows, object(), DELETION_DEFAULTS)
        self.assertEqual([example.label for example in result], [0, 1])
        self.assertEqual([call.args[1] for call in delete.call_args_list], [0, 1])
        with self.assertRaisesRegex(ValueError, "reserved"):
            extract_examples([(2, {"tweet": "[START] hi", "Toxicity": "0"})],
                             object(), DELETION_DEFAULTS)

    def test_saved_split_validation_and_duplicate_isolation(self):
        with tempfile.TemporaryDirectory() as directory:
            data = Path(directory) / "data.csv"
            with data.open("w", newline="", encoding="utf-8") as output:
                writer = csv.DictWriter(output, fieldnames=["Toxicity", "tweet"])
                writer.writeheader()
                for label in (0, 1):
                    for index in range(6):
                        writer.writerow({"Toxicity": label, "tweet": f"{label} text {index}"})
                writer.writerow({"Toxicity": 0, "tweet": "0  TEXT  0"})
            split = split_tweets_three_way(data).provenance
            rows = load_saved_rows(data, split)
            self.assertEqual(set(rows), {"train", "validation"})
            all_rows = load_saved_rows(data, split, include_test=True)
            self.assertEqual(set(all_rows), {"train", "validation", "test"})
            for name in rows:
                self.assertEqual([i for i, _ in rows[name]], split["row_indices"][name])
            self.assertEqual(
                [i for i, _ in all_rows["test"]], split["row_indices"]["test"]
            )
            duplicate_split = json.loads(json.dumps(split))
            source = next(name for name, indices in duplicate_split["row_indices"].items()
                          if 12 in indices)
            target = "test" if source != "test" else "train"
            duplicate_split["row_indices"][source].remove(12)
            duplicate_split["row_indices"][target].append(12)
            with self.assertRaisesRegex(ValueError, "duplicate tweets"):
                load_saved_rows(data, duplicate_split)
            bad = json.loads(json.dumps(split))
            bad["row_indices"]["train"].append(bad["row_indices"]["test"][0])
            with self.assertRaisesRegex(ValueError, "more than once"):
                load_saved_rows(data, bad)
            data.write_text(data.read_text() + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "does not match"):
                load_saved_rows(data, split)


@unittest.skipUnless(HAS_TOKENIZER_DEPS, "Transformers tokenizer dependencies required")
class GeneratorTokenizerTests(unittest.TestCase):
    def test_real_gpt_tokenizer_markers_and_reload(self):
        from transformers import AutoTokenizer

        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory)
            tokenizer = make_tokenizer(checkpoint)
            tokenizer.add_special_tokens({
                "additional_special_tokens": list(MARKERS[:3]),
                "eos_token": MARKERS[3], "pad_token": MARKERS[4],
            })
            tokenizer.save_pretrained(checkpoint)
            tokenizer = AutoTokenizer.from_pretrained(checkpoint)
            example = Example(7, 0, "nice words", "words", ("nice",))
            encoded = encode_example(example, tokenizer, 64)
            prompt_end = encoded["input_ids"].index(tokenizer.convert_tokens_to_ids("[START]"))
            self.assertEqual(encoded["labels"][:prompt_end + 1], [-100] * (prompt_end + 1))
            self.assertEqual(encoded["labels"][prompt_end + 1:-1],
                             tokenizer.encode(example.text, add_special_tokens=False))
            self.assertEqual(encoded["labels"][-1], tokenizer.eos_token_id)


@unittest.skipUnless(HAS_TRAINING_DEPS, "PyTorch and Transformers training dependencies required")
class GeneratorSmokeTests(unittest.TestCase):
    def test_tiny_local_gpt_checkpoint_trains_and_reloads(self):
        from transformers import OpenAIGPTConfig, OpenAIGPTLMHeadModel, OpenAIGPTTokenizerFast

        from gst.classifier_artifacts import train_classifiers
        from gst.train_generator import collate_examples, train_generator

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "initial"
            checkpoint.mkdir()
            tokenizer = make_tokenizer(checkpoint)
            tokenizer.save_pretrained(checkpoint)
            OpenAIGPTLMHeadModel(OpenAIGPTConfig(
                vocab_size=len(tokenizer), n_positions=64, n_ctx=64,
                n_embd=16, n_layer=1, n_head=2,
            )).save_pretrained(checkpoint)
            data = root / "tweets.csv"
            with data.open("w", newline="", encoding="utf-8") as output:
                writer = csv.DictWriter(output, fieldnames=["Toxicity", "tweet"])
                writer.writeheader()
                for label in (0, 1):
                    for index in range(10):
                        writer.writerow({"Toxicity": label, "tweet": f"word{label} {index}"})
            classifiers = root / "classifiers"
            train_classifiers(
                data, classifiers, draws=1, parallel_data_path=None
            )
            output = root / "generator"
            result = train_generator(data, classifiers, output, model_name=str(checkpoint),
                                     epochs=2, batch_size=4, max_length=64)
            self.assertEqual(result["best_validation_loss"],
                             min(item["validation_loss"] for item in result["history"]))
            self.assertEqual(result["heldout_test"]["examples"], 2)
            self.assertEqual(result["heldout_test"]["classes"], {"0": 1, "1": 1})
            self.assertGreater(result["heldout_test"]["target_tokens"], 0)
            self.assertTrue(math.isfinite(result["heldout_test"]["token_weighted_loss"]))
            self.assertEqual(
                result["context_filter"]["excluded_overlength"],
                {"train": [], "validation": []},
            )
            reloaded = OpenAIGPTLMHeadModel.from_pretrained(output / "best")
            restored_tokenizer = OpenAIGPTTokenizerFast.from_pretrained(output / "best")
            self.assertEqual(reloaded.config.vocab_size, len(restored_tokenizer))
            self.assertEqual(restored_tokenizer.eos_token, "[EOS]")
            examples = [encode_example(Example(1, 0, "word", "", ()), restored_tokenizer, 64),
                        encode_example(Example(2, 0, "word longer", "", ()), restored_tokenizer, 64)]
            batch = collate_examples(examples, restored_tokenizer.pad_token_id)
            self.assertEqual(batch["attention_mask"][0, -1].item(), 0)
            self.assertEqual(batch["labels"][0, -1].item(), -100)
            self.assertTrue(reloaded(**batch).loss.isfinite().item())
            self.assertEqual(json.loads((output / "metadata.json").read_text()), result)


if __name__ == "__main__":
    unittest.main()
