"""Metrics shared by every method: coverage, width, excess size, interval score."""
from __future__ import annotations

import math

import numpy as np


def coverage_regression(y: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> float:
    y = np.asarray(y)
    return float(np.mean((y >= lower) & (y <= upper)))


def mean_width(lower: np.ndarray, upper: np.ndarray) -> float:
    return float(np.mean(np.asarray(upper) - np.asarray(lower)))


def infinite_rate_regression(lower: np.ndarray, upper: np.ndarray) -> float:
    lower = np.asarray(lower)
    upper = np.asarray(upper)
    return float(np.mean(np.isinf(lower) | np.isinf(upper)))


def interval_score(
    y: np.ndarray, lower: np.ndarray, upper: np.ndarray, alpha: float
) -> float:
    """IS_alpha(l, u; y) = (u-l) + (2/a)(l-y)1{y<l} + (2/a)(y-u)1{y>u}."""
    y = np.asarray(y)
    lower = np.asarray(lower)
    upper = np.asarray(upper)
    width = upper - lower
    below = (2.0 / alpha) * np.where(y < lower, lower - y, 0.0)
    above = (2.0 / alpha) * np.where(y > upper, y - upper, 0.0)
    return float(np.mean(width + below + above))


def coverage_classification(y_idx: np.ndarray, keep: np.ndarray) -> float:
    """keep: boolean (m, K). y_idx: (m,) true label index."""
    m = len(y_idx)
    return float(np.mean(keep[np.arange(m), y_idx]))


def set_sizes(keep: np.ndarray) -> np.ndarray:
    return keep.sum(axis=1)


def mean_excess_size(keep: np.ndarray) -> float:
    sizes = set_sizes(keep)
    return float(np.mean(np.maximum(sizes - 1, 0)))


def singleton_rate(keep: np.ndarray) -> float:
    return float(np.mean(set_sizes(keep) == 1))


def empty_rate(keep: np.ndarray) -> float:
    return float(np.mean(set_sizes(keep) == 0))


def binomial_95_band(n: int, p: float) -> tuple:
    """Normal-approximation 95% band for a binomial proportion (n trials, rate p)."""
    se = math.sqrt(p * (1 - p) / n)
    return (p - 1.96 * se, p + 1.96 * se)
