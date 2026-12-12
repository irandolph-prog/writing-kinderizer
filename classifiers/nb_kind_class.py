"""
A Naive Bayes classifier for classifying tweet-length English strings as kind or unkind.
"""

import math
import re
from collections import Counter


class NaiveBayesKindClassifier:
	"""
	Multinomial Naive Bayes classifier; 1 means unkind and 0 means kind.
	
	members:
		alpha: Positive finite Laplace smoothing parameter.
		_fitted: Whether the classifier has been trained.
		_vocabulary: Set of tokens observed in the training data.
		_counts: Token counts for each class.
		_log_priors: Log prior probabilities for each class.
		_denominators: Smoothed token count totals for each class.
		
    methods:
		__init__(alpha=1.0): Initialize the classifier with a positive finite smoothing parameter.
		_tokens(text): Tokenize text into case-folded word tokens.
		fit(texts, labels): Learn token counts and class priors from labeled training data.
		predict_proba(texts): Return (kind, unkind) probabilities for each input string.
		predict(texts): Return a binary label for each input string.
	
	"""

	def __init__(self, alpha=1.0):
		if not math.isfinite(alpha) or alpha <= 0:
			raise ValueError("alpha must be a positive finite number")
		self.alpha = alpha
		self._fitted = False

	@staticmethod
	def _tokens(text):
		"""Tokenize text into case-folded word tokens."""
		return re.findall(r"\b\w+\b", text.casefold())

	def fit(self, texts, labels):
		"""Learn from an iterable of strings and corresponding binary labels."""
		texts, labels = list(texts), list(labels)
		if len(texts) != len(labels) or not texts:
			raise ValueError("texts and labels must have the same nonzero length")
		if set(labels) != {0, 1}:
			raise ValueError("labels must include both 0 (kind) and 1 (unkind)")

		counts = {0: Counter(), 1: Counter()}   # Token counts for kind (0) and unkind (1) classes.
		class_counts = Counter(labels)          # Number of training examples in each class.
		for text, label in zip(texts, labels):
			counts[label].update(self._tokens(text))

		self._vocabulary = set(counts[0]) | set(counts[1])  # Unique tokens across both classes.
		self._counts = counts
		
        
		self._log_priors = {
			label: math.log(class_counts[label] / len(labels)) for label in (0, 1)
		}
		self._denominators = {
			label: sum(counts[label].values()) + self.alpha * len(self._vocabulary)
			for label in (0, 1)
		}
		self._fitted = True
		return self

	def predict_proba(self, texts):
		"""Return (kind, unkind) probabilities for each input string."""
		if not self._fitted:
			raise ValueError("classifier must be fitted before prediction")

		probabilities = []
		for text in texts:
			tokens = Counter(token for token in self._tokens(text) if token in self._vocabulary)
			scores = []
			for label in (0, 1):
				score = self._log_priors[label]
				for token, count in tokens.items():
					score += count * math.log(
						(self._counts[label][token] + self.alpha) / self._denominators[label]
					)
				scores.append(score)
			maximum = max(scores)
			weights = [math.exp(score - maximum) for score in scores]
			total = sum(weights)
			probabilities.append(tuple(weight / total for weight in weights))
		return probabilities

	def predict(self, texts):
		"""Return 0 for kind and 1 for unkind predictions."""
		return [int(unkind > kind) for kind, unkind in self.predict_proba(texts)]

