# Writing Kinderizer

Collaborators: run [setup_data.ipynb](setup_data.ipynb) to create the local data directories and download the Kaggle dataset before running [train.ipynb](train.ipynb). Clone repo within cs159 server, use kernel `conda activate cs159env`.

## Evaluate the delete step

After setting up the dataset and activating `cs159env`, run:

```sh
python -m gst.evaluate_delete --limit 100 --seed 25
python -m unittest discover tests
```

The evaluator uses the existing 80/20 split of `data/raw/toxic-tweets.csv` (`Toxicity` and `tweet` columns). Labels are 1 for unkind and 0 for kind. It trains Naive Bayes for deletion and a separate Bayesian Naive Bayes on the training split to judge style. The Bayesian model is a separate model, not ground truth or independent training data; it can share biases with the deletion model. Its posterior draws can be memory-intensive; use `--draws` to adjust the default of 32. Run `python -m gst.evaluate_delete --help` for sampling, threshold, deletion, and display options.

The table compares deletion with no-op, random deletion, and a smoothed training-count lexicon. Random and lexicon baselines delete the same number of word tokens as the delete step for each tweet. Scores are predicted unkind probabilities; fractions below the threshold use a strict comparison. The separate evaluator's shift rate is the fraction moving from at or above the threshold to below it. Token retention and multiset Jaccard overlap are averaged per tweet; an input and output with no word tokens have retention and overlap 1. Empty outputs remain in all metrics. The existing row-level split does not prevent duplicate tweets from appearing in both train and test sets.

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