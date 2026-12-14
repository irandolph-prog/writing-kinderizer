# Writing Kinderizer

Collaborators: run [setup_data.ipynb](setup_data.ipynb) to create the local data directories and download the Kaggle dataset before running [train.ipynb](train.ipynb). Clone repo within cs159 server, use kernel `conda activate cs159env`.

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

The manifest records the source file's SHA-256, seed, requested fractions, class counts, and zero-based data-row indices for each split. It is created only if it does not already exist. Preserve it and the exact source CSV to reproduce or audit the split. Tweets are grouped by case-folding and normalizing whitespace, without changing their original text. Conflicting labels for a group are rejected. Each class must have at least three distinct groups; grouped duplicates mean actual proportions can differ from requested fractions. Only training rows should be used to fit classifiers and build the retrieval index; use validation for model selection and test only for final evaluation.

The existing `split_tweets` still returns two lists, but now honors `train_fraction` and keeps duplicate groups together. Its membership may therefore differ from earlier runs and from the three-way split, even with the same seed. Do not mix artifacts from these different splits when evaluating generation.

## Train the gate and deletion classifiers

With the dataset and `cs159env` available, train both classifiers on the three-way split's training rows:

```sh
python -m gst.classifier_artifacts --data data/raw/toxic-tweets.csv \
  --output-dir data/gst-classifiers --split-seed 25 --model-seed 25 --draws 32
```

The output directory must not already exist. It contains separate `gate.npz` and `deletion.json` model files and a `metadata.json` file with their checksums, parameters, package versions, and complete split provenance. The artifacts contain learned vocabulary and may be sensitive. Posterior draws can be memory-intensive; `--draws` controls their number. If saving fails, the incomplete output directory must be removed or a different output path selected before retrying.

Load the fitted models and classify the original tweet as follows:

```python
from gst.classifier_artifacts import classify_original, load_classifiers

gate, deletion_classifier = load_classifiers("data/gst-classifiers")
label = classify_original(gate, "Your original tweet")
# 0 = kind; 1 = unkind
```

The gate uses the Bayesian classifier's existing decision rule: unkind probability must be strictly greater than kind probability; a tie is kind. Errors are raised to the caller. The saved split metadata identifies the training rows and must also be used for subsequent validation, test evaluation, and retrieval-index construction. This step does not yet connect the gate to generation.

## Evaluate the delete step

After setting up the dataset and activating `cs159env`, run:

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

This follows the paper's content-based retrieval structure, but attribute extraction uses this project's classifier-score deletion heuristic, not the paper's BERT-attention method. Generation is not implemented.