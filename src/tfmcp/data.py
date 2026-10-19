"""Synthetic sanity sets (test 1 and test 3). The OpenML loader is added in
issue #3 (data layer); this module starts with only the synthetic generators
tests 1-5 need.
"""
from __future__ import annotations

from typing import Tuple

import numpy as np

N_SYNTH_FEATURES = 5
N_SYNTH_CLASSES = 5
_TRUE_CLF_SEED = 20261020  # fixes the "known" multinomial-logistic model


def make_synthetic_regression(
    n_train: int, n_test: int, seed: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """y = sin(x1) + x2^2 + heteroscedastic Gaussian noise, 5 features."""
    rng = np.random.default_rng(seed)
    n = n_train + n_test
    X = rng.normal(size=(n, N_SYNTH_FEATURES))
    mean = np.sin(X[:, 0]) + X[:, 1] ** 2
    noise_scale = 0.3 + 0.5 * np.abs(X[:, 2])
    y = mean + rng.normal(size=n) * noise_scale
    return X[:n_train], y[:n_train], X[n_train:], y[n_train:]


def _true_classification_params(
    n_features: int = N_SYNTH_FEATURES, n_classes: int = N_SYNTH_CLASSES
):
    rng = np.random.default_rng(_TRUE_CLF_SEED)
    W = rng.normal(scale=1.0, size=(n_features, n_classes))
    b = rng.normal(scale=0.5, size=n_classes)
    return W, b


def make_synthetic_classification(
    n_train: int, n_test: int, seed: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """5 classes from a known multinomial-logistic model, 5 features."""
    rng = np.random.default_rng(seed)
    W, b = _true_classification_params()
    n = n_train + n_test
    X = rng.normal(size=(n, N_SYNTH_FEATURES))
    logits = X @ W + b
    logits = logits - logits.max(axis=1, keepdims=True)
    probs = np.exp(logits)
    probs /= probs.sum(axis=1, keepdims=True)
    y = np.array([rng.choice(N_SYNTH_CLASSES, p=probs[i]) for i in range(n)])
    return X[:n_train], y[:n_train], X[n_train:], y[n_train:]
