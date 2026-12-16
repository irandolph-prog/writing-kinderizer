# Writing Kinderizer

Create and activate a project-local environment from the repository root, then install the project and training dependencies and register its Jupyter kernel:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -r requirements-gst.txt
python -m ipykernel install --user --name writing-kinderizer --display-name "Python (.venv)"
```

Select the `Python (.venv)` kernel in the notebooks. Install the Kaggle CLI with `python -m pip install kaggle`, configure Kaggle authentication, then run [setup_data.ipynb](setup_data.ipynb) from the repository root. It downloads both datasets needed by the new stack. Follow the classifier, generator, and fine-tuning commands below in order. [train.ipynb](train.ipynb) is an optional classifier comparison notebook; it is not required for the saved GST pipeline.

## Download ParaDetox

Classifier training also uses the ParaDetox parallel detoxification dataset from [s-nlp/paradetox](https://github.com/s-nlp/paradetox). The setup notebook downloads the pinned TSV under ignored `data/` (it is not committed). To download or verify it manually:

```sh
mkdir -p data/raw
curl -L --fail \
  https://raw.githubusercontent.com/s-nlp/paradetox/d97b17d0813539cf05c74f9cdb5e66372704ca57/paradetox/paradetox.tsv \
  --output data/raw/paradetox.tsv
printf '%s  %s\n' \
  '6e5e80def7deaf4a3410f7de6c638c13f100ce5ece09ee84a47f6f14ab69a0cd' \
  'data/raw/paradetox.tsv' | sha256sum --check
```

The upstream commit and the SHA-256 of the downloaded file are also recorded in the classifier artifact metadata.

## Split the dataset

For generation, create one train/validation/test split and save its provenance:

```python
from train_split import split_tweets_three_way

splits = split_tweets_three_way(
    path="data/raw/toxic-tweets.csv", rand=25,
    train_fraction=0.8, validation_fraction=0.1,
    manifest_path="data/split-manifest.json",
)
train_tweets, validation_tweets, test_tweets = splits[:3]
```

The manifest records the source file's SHA-256, seed, requested fractions, class counts, and zero-based data-row indices for each split. It is created only if it does not already exist. Preserve it and the exact source CSV to reproduce or audit the split. Tweet text is grouped by case-folding and whitespace normalization without changing the original text; the toxicity label is also part of the grouping key. Same-label duplicates stay together, while identical text with conflicting labels is split as separate class-specific groups. Each class must have at least three distinct groups; grouped duplicates mean actual proportions can differ from requested fractions. Only training rows should be used to fit classifiers and build the retrieval index; use validation for model selection and test only for final evaluation.

The existing `split_tweets` still returns two lists, but now honors `train_fraction` and keeps duplicate groups together. Its membership may therefore differ from earlier runs and from the three-way split, even with the same seed. Do not mix artifacts from these different splits when evaluating generation.

## Train the gate and deletion classifiers

With both datasets and project `.venv` active, train both classifiers on the three-way split's original training rows plus every ParaDetox message:

```sh
python -m gst.classifier_artifacts --data data/raw/toxic-tweets.csv \
  --parallel-data data/raw/paradetox.tsv \
  --output-dir data/gst-classifiers-paradetox \
  --split-seed 25 --model-seed 25 --draws 32
```

Each toxic source is labeled unkind (1); every nonempty `neutral1`, `neutral2`, and `neutral3` rewrite is added as a separate kind example (0). All ParaDetox messages are used for fitting; the original Toxic Tweets validation and test partitions remain excluded. The output directory must not already exist. It contains separate `gate.npz` and `deletion.json` model files and a `metadata.json` file with their checksums, parameters, package versions, original split provenance, ParaDetox file checksum, label mapping, and message counts. The artifacts contain learned vocabulary and may be sensitive. Posterior draws can be memory-intensive; `--draws` controls their number. If saving fails, the incomplete output directory must be removed or a different output path selected before retrying.

Load the fitted models and classify the original tweet as follows:

```python
from gst.classifier_artifacts import classify_original, load_classifiers

gate, deletion_classifier = load_classifiers("data/gst-classifiers-paradetox")
label = classify_original(gate, "Your original tweet")
# 0 = kind; 1 = unkind
```

The gate uses the Bayesian classifier's existing decision rule: unkind probability must be strictly greater than kind probability; a tie is kind. Errors are raised to the caller. The saved split metadata identifies the training rows and must also be used for subsequent validation, test evaluation, and retrieval-index construction.

## Train the guided generator

Install the additional training dependencies in `.venv`, then use the same CSV and classifier artifacts:

```sh
python -m pip install -r requirements-gst.txt
python -m gst.train_generator --data data/raw/toxic-tweets.csv \
  --classifier-dir data/gst-classifiers-paradetox \
  --output-dir data/gst-generator-paradetox-base
```

By default this downloads the pretrained Hugging Face `openai-gpt` GPT-1 checkpoint and its BPE tokenizer; it is not an OpenAI API model. Its fast tokenizer lowercases text, so capitalization is not preserved in the reconstruction target. The first run needs access to the checkpoint or a populated local Hugging Face cache. `--model` can specify a local GPT-1 checkpoint. Training uses CUDA if available, otherwise CPU. See `python -m gst.train_generator --help` for training and deletion settings; use the same deletion settings when subsequently preparing retrieval and inference inputs.

The trainer verifies the CSV hash and the complete saved split, including duplicate isolation. It extracts skeletons and attributes for **both** classes using the saved deterministic NB deletion classifier; the BNB gate is not applied during reconstruction training. Only training rows supply replacement attributes. With a seeded random selection, `floor(training rows / 20)` examples each request same-class and opposite-class attributes from another training row. If a replacement pool is unavailable the original attributes are retained and the shortfall is reported; fewer than 20 training rows request no replacements. Validation uses its own unmodified attributes. Test rows do not affect training or checkpoint selection; after selecting the best checkpoint, the trainer reports held-out, token-weighted reconstruction loss using the original test attributes. Empty skeletons and attributes are retained and counted.

The format is `[ATTRS] attributes [CONT_START] skeleton [START] original tweet [EOS]`, without a style marker. Prompt and padding tokens are masked from the loss, and EOS is trained. Inputs containing reserved marker strings fail explicitly. Training and validation examples exceeding the effective context limit (default 512 tokens, including prompt and target) are excluded and recorded by zero-based row index and required token count; overlength test examples fail rather than being silently dropped or truncated. If replacement attributes would make a training example too long, the example's original attributes are retained and the fallback is recorded. Attribute extraction uses this project's NB score-reduction heuristic rather than the paper's BERT-attention deletion.

The output directory must be new. `best/` contains the model and tokenizer selected by minimum token-weighted validation reconstruction loss; `metadata.json` records split and classifier provenance, settings, extraction and replacement counts, and epoch losses. The split and model artifacts can contain sensitive dataset-derived information. If training fails after creating the directory, select a new output path or remove the incomplete directory before retrying. Seeds control sampling and initialization, but hardware and PyTorch operations can affect exact reproducibility. Training itself is reconstruction-only; the next section composes the trained pieces for inference.

## Fine-tune on parallel neutral rewrites

The downloaded ParaDetox TSV has a toxic source and up to three neutral rewrites per row. Fine-tune the matching base generator and save a separate checkpoint:

```sh
python -m gst.finetune_parallel \
  --parallel-data data/raw/paradetox.tsv \
  --classifier-dir data/gst-classifiers-paradetox \
  --base-generator-dir data/gst-generator-paradetox-base \
  --output-dir data/gst-generator-paradetox-v2
```

The fine-tuner requires classifier artifacts compatible with the base generator. It splits by normalized toxic source before expanding rewrites, so alternatives for a source stay within one partition. Training inputs use the same generator prompt as inference: a skeleton extracted from the toxic source and attributes extracted from each neutral target. Validation loss selects `best/`; held-out loss and the kind gate's reference acceptance rate are reported in `metadata.json`. Because the classifier trainer fits on all ParaDetox messages, that gate rate is in-sample when the same TSV is used; treat it as a diagnostic, not an independent quality score. The output is a normal generator artifact and can be passed as `generator_dir` to `load_style_transfer`. Keep the parallel data, split metadata, and resulting checkpoint private with the other dataset-derived artifacts.

## Run style transfer

After training the ParaDetox-augmented classifiers, base generator, and fine-tuned generator, load the integrated pipeline:

```python
from gst.style_transfer import load_style_transfer

pipeline = load_style_transfer(
    "data/raw/toxic-tweets.csv",
    "data/gst-classifiers-paradetox",
    "data/gst-generator-paradetox-v2",
)
result = pipeline.transfer("A tweet to transform")
print(result.text)
```

The saved gate returns kind-labeled inputs unchanged. For unkind inputs, the pipeline deletes classifier-selected spans, retrieves kind attributes from training examples, and beam-decodes the reconstruction model. Generated and retrieved candidates must pass the kind gate and retain minimum lexical overlap (default 0.2 multiset Jaccard) with the source skeleton; deletion-only fallbacks must pass the gate. If no candidate passes, it raises `NoKindRewriteError`. The gate and lexical overlap are model checks, not guarantees of human-perceived kindness or meaning. Run [style_transfer.ipynb](style_transfer.ipynb) for held-out checks and a side-by-side sample of up to ten original unkind tweets and gate-accepted rewrites; the originals may contain offensive language.

## Use the Kinderizer GUI

After preparing the classifier and generator artifacts described above, launch the simple web interface from the repository root:

```sh
python -m pip install -r requirements.txt
python -m pip install -r requirements-gst.txt
streamlit run app.py
```

Enter up to 280 characters and select **Kinderize**. Kind text is returned unchanged. For unkind text, the GUI uses a candidate that passes kindness, meaning-preservation, and fluency checks when available. If every candidate fails, it still shows the highest-ranked candidate as a clearly labeled best-effort rewrite; review it before use. The first run downloads the NLI, fluency, and instruction-model checkpoints and calibrates the fluency cutoff from the saved validation split. If no candidates can be generated at all, the GUI reports that no rewrite is available.

## Evaluate the delete step

After setting up the dataset and activating `.venv`, run:

```sh
python -m gst.evaluate_delete --limit 100 --seed 25
python -m unittest discover tests
```

The evaluator uses the two-way split of `data/raw/toxic-tweets.csv` (`Toxicity` and `tweet` columns), with an approximate 80/20 train/test ratio. Labels are 1 for unkind and 0 for kind. It trains Naive Bayes for deletion and a separate Bayesian Naive Bayes on the training split to judge style. The Bayesian model is a separate model, not ground truth or independent training data; it can share biases with the deletion model. Its posterior draws can be memory-intensive; use `--draws` to adjust the default of 32. Run `python -m gst.evaluate_delete --help` for sampling, threshold, deletion, and display options.

The table compares deletion with no-op, random deletion, and a smoothed training-count lexicon. Random and lexicon baselines delete the same number of word tokens as the delete step for each tweet. Scores are predicted unkind probabilities; fractions below the threshold use a strict comparison. The separate evaluator's shift rate is the fraction moving from at or above the threshold to below it. Token retention and multiset Jaccard overlap are averaged per tweet; an input and output with no word tokens have retention and overlap 1. Empty outputs remain in all metrics.

## Retrieve kind examples

Build a retrieval index once from trusted kind **training** tweets, then query it with a skeleton produced by `delete_toks`:

```python
from gst.del_ret_gen import DeleteRetrieveGenerate
from train_split import split_tweets

train_tweets, _ = split_tweets()
kind_tweets = [row["tweet"] for row in train_tweets if row["Toxicity"] == "0"]
drg = DeleteRetrieveGenerate(fitted_toxicity_model, toxic_label=1)
drg.fit_retrieval(kind_tweets)
source_skeleton = drg.delete_toks("you are awful")
matches = drg.retrieve_candidate(source_skeleton, n=3)
for match in matches:
    print(match.tweet, match.skeleton, match.attributes)
```

`fitted_toxicity_model` must be a trained binary classifier. Candidates must be trusted kind tweets; the index does not verify their labels. `fit_retrieval` runs the existing deletion algorithm against the **kind** class on each candidate, then indexes the remaining content. Its `max_deletions`, `threshold`, `min_gain`, and `max_span_tokens` keyword arguments control this extraction and default to the same values as `delete_toks`. Indexing can be expensive because each candidate requires multiple classifier predictions.

Retrieval returns up to `n` `RetrievalMatch` records, ranked by word-level TF-IDF cosine similarity between the source and target skeletons, with ties in input order. Each record contains the original `tweet`, its content `skeleton`, and an `attributes` tuple of removed phrases in their original order. A candidate may have no extracted attributes. Candidates with empty content are skipped; fitting fails if none have content. Empty queries and queries with no shared words return an empty list. The tokenizer case-folds words and retains hashtags, mentions, and contractions, so lexical retrieval can miss semantically related tweets with different wording.

This follows the paper's content-based retrieval structure, but attribute extraction uses this project's classifier-score deletion heuristic, not the paper's BERT-attention method. The retrieval index is composed with the classifier gate and trained reconstruction model by `gst.style_transfer`; this remains a baseline rather than a guarantee of semantic preservation.

## Meaning-preserving rewrite verification

The existing `gst.style_transfer` path is the original gate-and-overlap baseline. For stronger meaning and fluency checks, build `gst.verified_style_transfer.StyleTransferPipeline`. It gates each original tweet first; kind tweets pass through unchanged. Unkind tweets get protected deletion, retrieval from kind training examples, and candidate generation from both G-GST and an instruction-tuned model. A candidate is returned only if protected names/handles, numbers, and negation are retained; bidirectional NLI against the content skeleton passes; fluency is within an in-domain cutoff; and the separate NB kind classifier accepts it. Missing retrieved kind attributes or candidates that fail any check return the original with `no_rewrite`.

```python
import json

from gst.classifier_artifacts import load_classifiers
from gst.del_ret_gen import DeleteRetrieveGenerate
from gst.evaluate_transfer import evaluate_rows, write_review_sheet
from gst.quality import (
    CandidateVerifier,
    CausalLanguageModelFluencyScorer,
    TransformerEntailmentScorer,
)
from gst.train_generator import load_saved_rows
from gst.verified_style_transfer import (
    HuggingFaceCandidateGenerator,
    StyleTransferPipeline,
)

data_path = "data/raw/toxic-tweets.csv"
classifier_dir = "data/gst-classifiers-paradetox"
with open(f"{classifier_dir}/metadata.json", encoding="utf-8") as source:
    classifier_metadata = json.load(source)
with open("data/gst-generator-paradetox-v2/metadata.json", encoding="utf-8") as source:
    generator_metadata = json.load(source)
deletion_settings = generator_metadata["settings"]["deletion"]
gate, deletion_classifier = load_classifiers(classifier_dir)
rows = load_saved_rows(data_path, classifier_metadata["split"], include_test=True)
kind_training = [
    row["tweet"] for _, row in rows["train"] if row["Toxicity"] == "0"
]
kind_validation = [
    row["tweet"] for _, row in rows["validation"] if row["Toxicity"] == "0"
]
drg = DeleteRetrieveGenerate(deletion_classifier, toxic_label=1)
drg.fit_retrieval(kind_training, **deletion_settings)

fluency = CausalLanguageModelFluencyScorer.from_pretrained("distilgpt2")
fluency_limit = fluency.calibrate(kind_validation, percentile=95)
verifier = CandidateVerifier(
    deletion_classifier,
    TransformerEntailmentScorer.from_pretrained(),
    fluency,
    min_entailment=0.65,
    max_fluency_loss=fluency_limit,
)
pipeline = StyleTransferPipeline(
    gate,
    drg,
    [
        HuggingFaceCandidateGenerator.from_pretrained(
            "data/gst-generator-paradetox-v2/best", mode="g-gst"
        ),
        HuggingFaceCandidateGenerator.from_pretrained(
            "Qwen/Qwen2.5-1.5B-Instruct", mode="instruction"
        ),
    ],
    verifier,
    deletion_settings=deletion_settings,
)

report, records = evaluate_rows(rows["test"], pipeline)
print(report)
review_mapping = write_review_sheet(records, "data/rewrite-human-review.csv")
```

Install `requirements-gst.txt` and ensure NumPy/PyMC are available. The first run downloads the configured NLI, fluency, and instruction checkpoints unless cached. The fluency cutoff uses the 95th percentile of validation-kind tweet losses; thresholds are starting points, not guarantees. Evaluation reports gate errors separately from kind pass-through, rewrites, abstentions, and unkind gate pass-throughs. The shuffled review CSV omits model scores and statuses; rate kindness, meaning preservation, and fluency from 1 to 5. Keep the CSV, ratings, and returned `review_mapping` private with the dataset, and do not tune thresholds against test ratings.

The paper supports reconstruction training and attribute-guided generation, but the current deletion step remains NB score-based rather than its BERT-attention Delete Transformer. Protected anchors, independent NLI/fluency filtering, the instruction-model path, and abstention are added safeguards; human review is still needed to assess meaning and coherence.