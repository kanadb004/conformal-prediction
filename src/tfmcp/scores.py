"""Conformity scores: LAC, APS (randomised, logged U), absolute residual, CQR."""
from __future__ import annotations

import math
from typing import Tuple

import numpy as np


def split_quantile_rank(n_cal: int, alpha: float) -> int:
    """1-indexed rank k = ceil((1-alpha)(n_cal+1)) of the split quantile."""
    return math.ceil((1 - alpha) * (n_cal + 1))


def split_quantile(scores: np.ndarray, alpha: float) -> float:
    """k-th smallest calibration score; +inf if the rank exceeds n_cal."""
    n_cal = len(scores)
    k = split_quantile_rank(n_cal, alpha)
    if k > n_cal:
        return math.inf
    return float(np.sort(scores)[k - 1])


def abs_residual_score(y: np.ndarray, pred: np.ndarray) -> np.ndarray:
    return np.abs(np.asarray(y) - np.asarray(pred))


def cqr_score(y: np.ndarray, q_lo: np.ndarray, q_hi: np.ndarray) -> np.ndarray:
    y = np.asarray(y)
    return np.maximum(q_lo - y, y - q_hi)


def lac_score(proba: np.ndarray, y_idx: np.ndarray) -> np.ndarray:
    """s = 1 - p_hat_y(x). Ties keep the label (conservative): no randomisation."""
    m = len(y_idx)
    return 1.0 - proba[np.arange(m), y_idx]


def lac_set(proba: np.ndarray, q: float) -> np.ndarray:
    """Boolean (m, K) mask of labels kept: keep y iff 1 - p_y(x) <= q."""
    if math.isinf(q):
        return np.ones_like(proba, dtype=bool)
    return proba >= (1.0 - q)


def aps_calibration_scores(
    proba: np.ndarray, y_idx: np.ndarray, u: np.ndarray
) -> np.ndarray:
    """Randomised APS score of the true label (Romano, Sesia & Candes 2020).

    score(x, y) = (sum of probabilities strictly ranked above y) + u * p_y(x),
    with u ~ Uniform(0, 1) logged per calibration point.
    """
    m = proba.shape[0]
    order = np.argsort(-proba, axis=1)
    ranks = np.argsort(order, axis=1)
    sorted_proba = np.take_along_axis(proba, order, axis=1)
    cumsum = np.cumsum(sorted_proba, axis=1)
    cum_before_sorted = cumsum - sorted_proba
    cum_before = np.take_along_axis(cum_before_sorted, ranks, axis=1)
    cum_before_y = cum_before[np.arange(m), y_idx]
    p_y = proba[np.arange(m), y_idx]
    return cum_before_y + u * p_y


def aps_set(proba: np.ndarray, q: float, u: np.ndarray) -> np.ndarray:
    """Boolean (m, K) mask of labels kept under randomised APS at threshold q."""
    if math.isinf(q):
        return np.ones_like(proba, dtype=bool)
    order = np.argsort(-proba, axis=1)
    sorted_proba = np.take_along_axis(proba, order, axis=1)
    cumsum = np.cumsum(sorted_proba, axis=1)
    cum_before_sorted = cumsum - sorted_proba
    scores_sorted = cum_before_sorted + u[:, None] * sorted_proba
    keep_sorted = scores_sorted <= q
    keep = np.empty_like(keep_sorted)
    np.put_along_axis(keep, order, keep_sorted, axis=1)
    return keep


def draw_u(m: int, rng: np.random.Generator) -> np.ndarray:
    return rng.uniform(0.0, 1.0, size=m)
