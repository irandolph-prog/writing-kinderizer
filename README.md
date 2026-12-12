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