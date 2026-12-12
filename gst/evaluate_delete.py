"""Compare the delete step with matched-budget baselines on held-out tweets."""

import argparse
import math
import random
import statistics
from collections import Counter

from classifiers.nb_kind_class import NaiveBayesKindClassifier
from gst.del_ret_gen import DeleteRetrieveGenerate, _WORD_PATTERN, score_toxicity
from train_split import split_tweets


TOXIC_LABEL = 0


def tokens(text):
    """Return deletion-step word tokens, normalized for counting."""
    return [match.group().casefold() for match in _WORD_PATTERN.finditer(text)]


def lexicon_scores(texts, labels, alpha=1.0):
    """Return smoothed log likelihood ratios and the ratio for unseen tokens."""
    counts = {0: Counter(), 1: Counter()}
    for text, label in zip(texts, labels):
        counts[label].update(tokens(text))
    vocabulary = counts[0].keys() | counts[1].keys()
    if not vocabulary:
        raise ValueError("training data must contain at least one word token")
    denominators = {
        label: sum(counts[label].values()) + alpha * len(vocabulary)
        for label in (0, 1)
    }

    def ratio(word):
        return math.log((counts[0][word] + alpha) / denominators[0]) - math.log(
            (counts[1][word] + alpha) / denominators[1]
        )

    return {word: ratio(word) for word in vocabulary}, ratio(None)


def remove_indices(text, indices):
    """Remove selected original word positions, preserving the delete step's cleanup."""
    for index in sorted(indices, reverse=True):
        spans = list(_WORD_PATTERN.finditer(text))
        span = spans[index]
        text = DeleteRetrieveGenerate._remove_word_span(text, span.start(), span.end())
    return text


def deleted_tokens(original, output):
    """Return removed token counts, preserving repeated occurrences."""
    original_counts = Counter(tokens(original))
    output_counts = Counter(tokens(output))
    if output_counts - original_counts:
        raise ValueError("output contains tokens not present in the input")
    return original_counts - output_counts


def make_outputs(texts, deleter, lexicon, unseen_score, rng, **delete_options):
    """Run all methods with random and lexicon budgets matched to the delete step."""
    outputs = {"no-op": [], "delete": [], "random": [], "lexicon": []}
    for text in texts:
        skeleton = deleter.delete_toks(text, **delete_options)
        words = tokens(text)
        count = sum(deleted_tokens(text, skeleton).values())
        random_indices = rng.sample(range(len(words)), count)
        lexicon_indices = sorted(
            range(len(words)),
            key=lambda index: (-lexicon.get(words[index], unseen_score), index),
        )[:count]
        outputs["no-op"].append(text)
        outputs["delete"].append(skeleton)
        outputs["random"].append(remove_indices(text, random_indices))
        outputs["lexicon"].append(remove_indices(text, lexicon_indices))
    return outputs


def summarize(originals, outputs, deletion_model, evaluator, threshold, top_n):
    """Summarize scores and token-based preservation for each method."""
    if not originals:
        raise ValueError("no held-out unkind tweets to evaluate")
    before = score_toxicity(originals, deletion_model, TOXIC_LABEL)
    style_before = score_toxicity(originals, evaluator, TOXIC_LABEL)
    results = {}
    for name, transformed in outputs.items():
        if len(transformed) != len(originals):
            raise ValueError("each method must return one output per input")
        after = score_toxicity(transformed, deletion_model, TOXIC_LABEL)
        style_after = score_toxicity(transformed, evaluator, TOXIC_LABEL)
        kept_fractions = []
        overlaps = []
        deleted = Counter()
        empty_count = 0
        for original, output in zip(originals, transformed):
            original_counts = Counter(tokens(original))
            output_counts = Counter(tokens(output))
            removed = deleted_tokens(original, output)
            deleted.update(removed)
            original_count = original_counts.total()
            kept_count = output_counts.total()
            kept_fractions.append(kept_count / original_count if original_count else 1.0)
            union = sum((original_counts | output_counts).values())
            overlap = sum((original_counts & output_counts).values())
            overlaps.append(overlap / union if union else 1.0)
            empty_count += not output.strip()
        size = len(originals)
        results[name] = {
            "before_mean": statistics.mean(before),
            "before_median": statistics.median(before),
            "after_mean": statistics.mean(after),
            "after_median": statistics.median(after),
            "below_threshold": sum(score < threshold for score in after) / size,
            "style_before_mean": statistics.mean(style_before),
            "style_after_mean": statistics.mean(style_after),
            "style_before_kind": sum(score < threshold for score in style_before) / size,
            "style_after_kind": sum(score < threshold for score in style_after) / size,
            "style_shift": sum(
                old >= threshold and new < threshold
                for old, new in zip(style_before, style_after)
            ) / size,
            "tokens_kept": statistics.mean(kept_fractions),
            "token_overlap": statistics.mean(overlaps),
            "emptied": empty_count / size,
            "mean_deleted": sum(deleted.values()) / size,
            "top_deleted": sorted(deleted.items(), key=lambda item: (-item[1], item[0]))[:top_n],
        }
    return results


def print_results(results, texts, outputs, threshold, examples):
    print(f"\nDeletion-model toxicity (fraction below {threshold:g}, strictly):")
    print(f"{'method':<10} {'before mean/median':>20} {'after mean/median':>20} {'below':>8}")
    for name, result in results.items():
        before = f"{result['before_mean']:.3f}/{result['before_median']:.3f}"
        after = f"{result['after_mean']:.3f}/{result['after_median']:.3f}"
        print(f"{name:<10} {before:>20} {after:>20} {result['below_threshold']:>8.3f}")

    print("\nSeparate Bayesian evaluator (kind = toxicity below threshold):")
    print(f"{'method':<10} {'tox before/after':>20} {'kind before/after':>20} {'shift':>8}")
    for name, result in results.items():
        scores = f"{result['style_before_mean']:.3f}/{result['style_after_mean']:.3f}"
        kind = f"{result['style_before_kind']:.3f}/{result['style_after_kind']:.3f}"
        print(f"{name:<10} {scores:>20} {kind:>20} {result['style_shift']:>8.3f}")

    print("\nContent preservation:")
    print(f"{'method':<10} {'kept':>8} {'overlap':>8} {'empty':>8} {'deleted':>9}  top deleted")
    for name, result in results.items():
        top = ", ".join(f"{word} ({count})" for word, count in result["top_deleted"]) or "-"
        print(
            f"{name:<10} {result['tokens_kept']:>8.3f} {result['token_overlap']:>8.3f} "
            f"{result['emptied']:>8.3f} {result['mean_deleted']:>9.2f}  {top}"
        )
    for index, text in enumerate(texts[:examples]):
        print(f"\nExample {index + 1}:\n  original: {text}")
        for name, transformed in outputs.items():
            if name != "no-op":
                print(f"  {name}: {transformed[index]}")


def nonnegative_int(value):
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be nonnegative")
    return number


def positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def probability(value):
    number = float(value)
    if not math.isfinite(number) or not 0 <= number <= 1:
        raise argparse.ArgumentTypeError("must be between 0 and 1")
    return number


def read_rows(rows):
    """Validate the dataset fields used for training and evaluation."""
    texts, labels = [], []
    for row in rows:
        text = row.get("tweet")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("each row must contain a nonempty tweet")
        label = row.get("Toxicity")
        if label not in ("0", "1"):
            raise ValueError(f"Toxicity must be 0 (unkind) or 1 (kind), got {label!r}")
        texts.append(text)
        labels.append(int(label))
    return texts, labels


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/raw/toxic-tweets.csv", help="input CSV path")
    parser.add_argument("--limit", type=positive_int, help="sample at most this many unkind test tweets")
    parser.add_argument("--seed", type=int, default=25, help="split, sample, and baseline seed")
    parser.add_argument("--threshold", type=probability, default=0.5)
    parser.add_argument("--max-deletions", type=nonnegative_int, default=3)
    parser.add_argument("--min-gain", type=probability, default=0.02)
    parser.add_argument("--max-span-tokens", type=positive_int, default=3)
    parser.add_argument("--draws", type=positive_int, default=32, help="Bayesian posterior draws")
    parser.add_argument("--top", type=nonnegative_int, default=10)
    parser.add_argument("--examples", type=nonnegative_int, default=3)
    args = parser.parse_args(argv)

    train, test = split_tweets(path=args.data, rand=args.seed)
    train_texts, train_labels = read_rows(train)
    heldout_texts, heldout_labels = read_rows(test)
    test_texts = [
        text for text, label in zip(heldout_texts, heldout_labels)
        if label == TOXIC_LABEL
    ]
    if not test_texts:
        raise ValueError("held-out split contains no unkind tweets")
    sample_rng = random.Random(args.seed)
    if args.limit is not None and args.limit < len(test_texts):
        test_texts = sample_rng.sample(test_texts, args.limit)

    deletion_model = NaiveBayesKindClassifier().fit(train_texts, train_labels)
    from classifiers.bayesian_nb_kind_class import BayesianNaiveBayesKindClassifier

    evaluator = BayesianNaiveBayesKindClassifier(
        n_samples=args.draws, random_seed=args.seed
    ).fit(train_texts, train_labels)
    lexicon, unseen_score = lexicon_scores(train_texts, train_labels)
    outputs = make_outputs(
        test_texts,
        DeleteRetrieveGenerate(deletion_model, toxic_label=TOXIC_LABEL),
        lexicon,
        unseen_score,
        random.Random(args.seed),
        max_deletions=args.max_deletions,
        threshold=args.threshold,
        min_gain=args.min_gain,
        max_span_tokens=args.max_span_tokens,
    )
    results = summarize(test_texts, outputs, deletion_model, evaluator, args.threshold, args.top)
    print(f"\nEvaluating {len(test_texts)} held-out unkind tweets (seed {args.seed}).")
    print_results(results, test_texts, outputs, args.threshold, args.examples)


if __name__ == "__main__":
    main()
