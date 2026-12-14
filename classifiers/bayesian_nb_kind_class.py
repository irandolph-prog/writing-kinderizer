"""Bayesian Naive Bayes classifier for kind (0) and unkind (1) text."""

import math
import re
from collections import Counter

import numpy as np
import pymc as pm


class BayesianNaiveBayesKindClassifier:
    """Classify text with posterior uncertainty over Naive Bayes parameters.

    The class prior and per-class token probabilities use Dirichlet priors.
    Since the multinomial likelihood is conjugate to the Dirichlet prior,
    fitting draws directly from the exact posterior with PyMC rather than
    approximating it with MCMC.

    Args:
        alpha: Positive Dirichlet prior concentration for each token.
        class_alpha: Positive Dirichlet prior concentration for each class.
        n_samples: Number of posterior parameter draws used for predictions.
        random_seed: Optional seed for reproducible posterior draws.
    """

    def __init__(
        self,
        alpha=1.0,
        class_alpha=1.0,
        n_samples=1000,
        random_seed=None,
    ):
        if not math.isfinite(alpha) or alpha <= 0:
            raise ValueError("alpha must be a positive finite number")
        if not math.isfinite(class_alpha) or class_alpha <= 0:
            raise ValueError("class_alpha must be a positive finite number")
        if (
            not isinstance(n_samples, int)
            or isinstance(n_samples, bool)
            or n_samples <= 0
        ):
            raise ValueError("n_samples must be a positive integer")

        self.alpha = alpha
        self.class_alpha = class_alpha
        self.n_samples = n_samples
        self.random_seed = random_seed
        self._fitted = False

    @staticmethod
    def _tokens(text):
        """Tokenize text into case-folded word tokens."""
        return re.findall(r"\b\w+\b", text.casefold())

    def fit(self, texts, labels):
        """Fit on an iterable of strings and corresponding binary labels."""
        texts, labels = list(texts), list(labels)
        if len(texts) != len(labels) or not texts:
            raise ValueError("texts and labels must have the same nonzero length")
        if set(labels) != {0, 1}:
            raise ValueError("labels must include both 0 (kind) and 1 (unkind)")

        token_counts = {0: Counter(), 1: Counter()}
        class_counts = Counter(labels)
        for text, label in zip(texts, labels):
            token_counts[label].update(self._tokens(text))

        vocabulary = sorted(token_counts[0].keys() | token_counts[1].keys())
        vocabulary_indices = {token: index for index, token in enumerate(vocabulary)}
        counts_by_class = np.asarray(
            [
                [token_counts[label][token] for token in vocabulary]
                for label in (0, 1)
            ],
            dtype=np.int64,
        )

        class_prior = np.full(2, self.class_alpha, dtype=float)
        class_prior += np.asarray([class_counts[label] for label in (0, 1)])
        posterior_distributions = [
            pm.Dirichlet.dist(a=class_prior),
        ]
        if vocabulary:
            token_prior = counts_by_class.astype(float) + self.alpha
            posterior_distributions.append(pm.Dirichlet.dist(a=token_prior))

        posterior_draws = pm.draw(
            posterior_distributions,
            draws=self.n_samples,
            random_seed=self.random_seed,
        )
        class_probability_samples = np.asarray(posterior_draws[0]).reshape(
            self.n_samples, 2
        )
        word_probability_samples = (
            np.asarray(posterior_draws[1]).reshape(self.n_samples, 2, len(vocabulary))
            if vocabulary else None
        )

        self._vocabulary = vocabulary_indices
        self._class_probability_samples = class_probability_samples
        self._word_probability_samples = word_probability_samples
        self._fitted = True
        return self

    def predict_proba(self, texts):
        """Return posterior mean (kind, unkind) probabilities for each string."""
        if not self._fitted:
            raise ValueError("classifier must be fitted before prediction")

        probabilities = []
        log_class_probabilities = np.log(
            np.clip(
                self._class_probability_samples,
                np.finfo(float).tiny,
                None,
            )
        )
        log_word_probabilities = None
        if self._word_probability_samples is not None:
            log_word_probabilities = np.log(
                np.clip(
                    self._word_probability_samples,
                    np.finfo(float).tiny,
                    None,
                )
            )

        for text in texts:
            token_counts = Counter(
                token
                for token in self._tokens(text)
                if token in self._vocabulary
            )
            log_scores = log_class_probabilities.copy()
            if token_counts:
                indices = np.fromiter(
                    (self._vocabulary[token] for token in token_counts),
                    dtype=np.intp,
                )
                counts = np.fromiter(token_counts.values(), dtype=float)
                log_scores += np.sum(
                    log_word_probabilities[:, :, indices] * counts[None, None, :],
                    axis=2,
                )

            log_scores -= np.max(log_scores, axis=1, keepdims=True)
            sample_probabilities = np.exp(log_scores)
            sample_probabilities /= np.sum(
                sample_probabilities,
                axis=1,
                keepdims=True,
            )
            mean_probabilities = np.mean(sample_probabilities, axis=0)
            probabilities.append(tuple(float(value) for value in mean_probabilities))

        return probabilities

    def predict(self, texts):
        """Return 0 for kind and 1 for unkind predictions."""
        return [int(unkind > kind) for kind, unkind in self.predict_proba(texts)]


def main():
    return None

if __name__ == "__main__":
    main()