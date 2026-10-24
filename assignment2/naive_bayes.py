"""From-scratch categorical Naive Bayes for raw MNIST pixels.

No class-average images or template distances are used. Each pixel is an
observed categorical variable with four fixed gray-level states.
"""

import numpy as np


def _validate_images(X):
    X = np.asarray(X)
    if X.ndim != 2 or X.shape[1] != 784:
        raise ValueError("X must have shape (n_samples, 784).")
    if not np.issubdtype(X.dtype, np.number) or np.iscomplexobj(X):
        raise ValueError("X must contain real numeric pixel values.")
    if not np.isfinite(X).all() or np.any(X < 0) or np.any(X > 255):
        raise ValueError("Pixels must be finite and in [0, 255].")
    return X


def _validate_labels(y, sample_count):
    y = np.asarray(y)
    if y.shape != (sample_count,) or not sample_count:
        raise ValueError("y must have shape (n_samples,) and training must be nonempty.")
    if not np.issubdtype(y.dtype, np.number) or np.iscomplexobj(y):
        raise ValueError("Labels must be integers in [0, 9].")
    if not np.isfinite(y).all() or np.any(y < 0) or np.any(y > 9) or np.any(y != np.floor(y)):
        raise ValueError("Labels must be integers in [0, 9].")
    return y.astype(np.int64)


class NaiveBayesClassifier:
    """Naive Bayes Protocol v1; four states per pixel, additive smoothing."""

    def __init__(self, alpha: float = 1.0):
        if not np.isfinite(alpha) or alpha <= 0:
            raise ValueError("alpha must be finite and strictly positive.")
        self.alpha = float(alpha)
        self.classes_ = np.arange(10)

    @staticmethod
    def _discretize(X):
        # Intervals [0,64), [64,128), [128,192), [192,256).
        return (X // 64).astype(np.intp)

    def fit(self, X, y):
        X = _validate_images(X)
        y = _validate_labels(y, len(X))
        pixel_states = self._discretize(X)
        self.class_count_ = np.bincount(y, minlength=10)
        self.class_log_prior_ = np.log(
            (self.class_count_ + self.alpha) / (len(y) + 10 * self.alpha)
        )
        self.pixel_state_counts_ = np.zeros((10, 784, 4), dtype=np.int64)
        pixel_offsets = np.arange(784) * 4
        for digit in self.classes_:
            indices = pixel_states[y == digit] + pixel_offsets
            self.pixel_state_counts_[digit] = np.bincount(
                indices.ravel(), minlength=784 * 4
            ).reshape(784, 4)
        self.pixel_log_probabilities_ = np.log(
            (self.pixel_state_counts_ + self.alpha)
            / (self.class_count_[:, None, None] + 4 * self.alpha)
        )
        return self

    def predict_log_joint(self, X):
        if not hasattr(self, "pixel_log_probabilities_"):
            raise RuntimeError("Call fit before prediction.")
        pixel_states = self._discretize(_validate_images(X))
        scores = np.empty((len(pixel_states), 10), dtype=np.float64)
        pixel_indices = np.arange(784)
        # Bound temporary lookup arrays rather than materializing N x 10 x 784.
        for start in range(0, len(pixel_states), 2048):
            block = pixel_states[start : start + 2048]
            for digit in self.classes_:
                scores[start : start + len(block), digit] = (
                    self.class_log_prior_[digit]
                    + self.pixel_log_probabilities_[digit, pixel_indices, block].sum(axis=1)
                )
        return scores

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_log_joint(X), axis=1)]

    def predict_proba(self, X):
        scores = self.predict_log_joint(X)
        probabilities = np.exp(scores - scores.max(axis=1, keepdims=True))
        return probabilities / probabilities.sum(axis=1, keepdims=True)
