import csv
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

from gst.finetune_parallel import load_parallel_splits, prepare_parallel_examples
from gst.train_generator import DELETION_DEFAULTS, MARKERS


HAS_TRAINING_DEPS = all(
    importlib.util.find_spec(name) is not None
    for name in ("numpy", "pymc", "torch", "transformers", "tokenizers")
)


class KeywordClassifier:
    @staticmethod
    def predict_proba(texts):
        results = []
        for text in texts:
            if "awful" in text:
                results.append((0.1, 0.9))
            elif "friendly" in text:
                results.append((0.9, 0.1))
            else:
                results.append((0.5, 0.5))
        return results


def write_parallel(path, rows):
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(
            output, fieldnames=("toxic", "neutral1", "neutral2", "neutral3"),
            delimiter="\t",
        )
        writer.writeheader()
        writer.writerows(rows)


class ParallelPreparationTests(unittest.TestCase):
    def test_split_is_deterministic_and_keeps_normalized_sources_together(self):
        with tempfile.TemporaryDirectory() as directory:
            data = Path(directory) / "parallel.tsv"
            rows = [
                {"toxic": f"source {index}", "neutral1": f"rewrite {index}",
                 "neutral2": "", "neutral3": ""}
                for index in range(6)
            ]
            rows.append({
                "toxic": " SOURCE  0 ", "neutral1": "another rewrite",
                "neutral2": "", "neutral3": "",
            })
            write_parallel(data, rows)

            first, provenance = load_parallel_splits(
                data, seed=18, train_fraction=0.6, validation_fraction=0.2
            )
            again, again_provenance = load_parallel_splits(
                data, seed=18, train_fraction=0.6, validation_fraction=0.2
            )

            self.assertEqual(first, again)
            self.assertEqual(provenance, again_provenance)
            memberships = {
                index: name for name, partition in first.items()
                for index, _ in partition
            }
            self.assertEqual(memberships[0], memberships[6])
            self.assertEqual(set(memberships.values()), {"train", "validation", "test"})
            self.assertEqual(provenance["rewrite_counts"]["train"]
                             + provenance["rewrite_counts"]["validation"]
                             + provenance["rewrite_counts"]["test"], 7)

    def test_parallel_pairs_use_toxic_skeleton_and_neutral_attributes(self):
        rows = [(
            4,
            {"toxic": "awful message", "neutral1": "friendly message",
             "neutral2": "message", "neutral3": ""},
        )]
        examples = prepare_parallel_examples(rows, KeywordClassifier())

        self.assertEqual(
            [(example.row_index, example.text, example.skeleton, example.attributes)
             for example in examples],
            [
                (4, "friendly message", "message", ("friendly",)),
                (4, "message", "message", ()),
            ],
        )

    def test_reserved_markers_are_rejected_in_rewrites(self):
        rows = [(
            2,
            {"toxic": "awful message", "neutral1": f"hello {MARKERS[2]}",
             "neutral2": "", "neutral3": ""},
        )]
        with self.assertRaisesRegex(ValueError, "reserved generator marker"):
            prepare_parallel_examples(rows, KeywordClassifier())

    def test_parallel_split_rejects_bad_schema_and_too_few_sources(self):
        with tempfile.TemporaryDirectory() as directory:
            data = Path(directory) / "parallel.tsv"
            data.write_text("toxic\tneutral1\nawful\tnice\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "must contain columns"):
                load_parallel_splits(data)

            write_parallel(data, [
                {"toxic": "same", "neutral1": "nice",
                 "neutral2": "", "neutral3": ""},
                {"toxic": " SAME ", "neutral1": "kind",
                 "neutral2": "", "neutral3": ""},
            ])
            with self.assertRaisesRegex(ValueError, "three distinct"):
                load_parallel_splits(data)


@unittest.skipUnless(HAS_TRAINING_DEPS, "PyTorch and Transformers training dependencies required")
class ParallelFineTuningSmokeTests(unittest.TestCase):
    def test_finetune_from_compatible_checkpoint_and_reload(self):
        import numpy as np
        from transformers import OpenAIGPTConfig, OpenAIGPTLMHeadModel, OpenAIGPTTokenizerFast

        from gst.classifier_artifacts import _sha256, train_classifiers
        from gst.finetune_parallel import finetune_parallel_generator

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            initial = root / "initial"
            initial.mkdir()
            chars = "abcdefghijklmnopqrstuvwxyz0123456789"
            vocab = {"<unk>": 0}
            for char in chars:
                vocab[char] = len(vocab)
                vocab[f"{char}</w>"] = len(vocab)
            (initial / "vocab.json").write_text(json.dumps(vocab), encoding="utf-8")
            (initial / "merges.txt").write_text("#version: 0.2\n", encoding="utf-8")
            tokenizer = OpenAIGPTTokenizerFast(
                vocab_file=str(initial / "vocab.json"),
                merges_file=str(initial / "merges.txt"),
                unk_token="<unk>",
            )
            tokenizer.add_special_tokens({
                "additional_special_tokens": list(MARKERS[:3]),
                "eos_token": MARKERS[3], "pad_token": MARKERS[4],
            })
            tokenizer.save_pretrained(initial)
            base_model = OpenAIGPTLMHeadModel(OpenAIGPTConfig(
                vocab_size=len(tokenizer), n_positions=64, n_ctx=64,
                n_embd=16, n_layer=1, n_head=2,
            ))
            base_model.save_pretrained(initial, safe_serialization=True)

            source_data = root / "classifier-data.csv"
            with source_data.open("w", newline="", encoding="utf-8") as output:
                writer = csv.DictWriter(output, fieldnames=("Toxicity", "tweet"))
                writer.writeheader()
                for label in (0, 1):
                    for index in range(10):
                        word = "kind" if label == 0 else "awful"
                        writer.writerow({
                            "Toxicity": label,
                            "tweet": f"{word} message {index}",
                        })
            classifier_dir = root / "classifiers"
            classifier_metadata = train_classifiers(
                source_data, classifier_dir, draws=1, parallel_data_path=None
            )
            base_dir = root / "base-generator"
            best_dir = base_dir / "best"
            best_dir.mkdir(parents=True)
            base_model.save_pretrained(best_dir, safe_serialization=True)
            tokenizer.save_pretrained(best_dir)
            base_metadata = {
                "version": 1,
                "model": "openai-gpt",
                "classifier_metadata_sha256": _sha256(classifier_dir / "metadata.json"),
                "classifier_sha256": classifier_metadata["sha256"],
                "split": classifier_metadata["split"],
                "settings": {
                    "deletion": DELETION_DEFAULTS,
                    "effective_context_limit": 64,
                },
            }
            (base_dir / "metadata.json").write_text(
                json.dumps(base_metadata), encoding="utf-8"
            )

            parallel_data = root / "parallel.tsv"
            write_parallel(parallel_data, [
                {"toxic": f"awful message {index}",
                 "neutral1": f"kind message {index}",
                 "neutral2": f"friendly message {index}",
                 "neutral3": ""}
                for index in range(12)
            ])
            output_dir = root / "fine-tuned"
            metadata = finetune_parallel_generator(
                parallel_data, classifier_dir, base_dir, output_dir,
                epochs=1, batch_size=4, max_length=64, seed=7,
            )

            self.assertEqual(metadata["fine_tuning"]["method"],
                             "parallel-toxic-to-neutral")
            self.assertGreater(metadata["fine_tuning"]["training_examples"], 0)
            self.assertEqual(metadata["fine_tuning"]["heldout_test"]["examples"], 2)
            self.assertEqual(
                metadata["fine_tuning"]["heldout_test"]["gate_kind_rate_scope"],
                "outside_parallel_training_data",
            )
            self.assertTrue(np.isfinite(
                metadata["fine_tuning"]["heldout_test"]["token_weighted_loss"]
            ))
            from gst.style_transfer import load_style_transfer

            pipeline = load_style_transfer(
                source_data, classifier_dir, output_dir
            )
            self.assertEqual(pipeline.context_limit, 64)
            restored = OpenAIGPTLMHeadModel.from_pretrained(output_dir / "best")
            restored_tokenizer = OpenAIGPTTokenizerFast.from_pretrained(output_dir / "best")
            self.assertEqual(restored.config.vocab_size, len(restored_tokenizer))
            self.assertEqual(restored_tokenizer.eos_token, MARKERS[3])


if __name__ == "__main__":
    unittest.main()
