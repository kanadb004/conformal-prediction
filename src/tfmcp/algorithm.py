"""The algorithm wrapper A that every conformal method calls.

Every method in ``methods.py`` interacts with a model only through
``Algorithm.fit_predict``. All symmetry fixes (canonical row order, seed
reset, global class mapping) live here so no method can bypass them.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Dict, Optional, Sequence

import numpy as np

# Miscoverage levels used throughout the pilot grid; every regression call
# returns quantiles at the levels these imply in a single pass.
ALPHA_LEVELS = (0.05, 0.10, 0.20)


def quantile_levels_for(alphas: Sequence[float] = ALPHA_LEVELS) -> list:
    """The regression quantile levels {alpha/2, 1-alpha/2} plus the median."""
    levels = {0.5}
    for a in alphas:
        levels.add(a / 2)
        levels.add(1 - a / 2)
    return sorted(levels)


DEFAULT_QUANTILE_LEVELS = quantile_levels_for()


@dataclass
class Prediction:
    """Output of one ``fit_predict`` call.

    Classification: ``proba`` has shape (m, K) over the global class map.
    Regression: ``median`` has shape (m,); ``quantiles`` maps level -> (m,).
    """

    proba: Optional[np.ndarray] = None
    median: Optional[np.ndarray] = None
    quantiles: Optional[Dict[float, np.ndarray]] = None
    missing_class_calls: int = 0

    def quantile(self, level: float) -> np.ndarray:
        if self.quantiles is None:
            raise ValueError("Prediction carries no quantiles")
        if level in self.quantiles:
            return self.quantiles[level]
        # Tolerate float round-off in the requested level.
        for lvl, arr in self.quantiles.items():
            if abs(lvl - level) < 1e-9:
                return arr
        raise KeyError(level)


class ClassMap:
    """Global label -> index map, built once from the full dataset."""

    def __init__(self, all_labels: Sequence) -> None:
        self.classes_ = np.unique(np.asarray(all_labels))
        self.index_ = {c: i for i, c in enumerate(self.classes_)}

    @property
    def n_classes(self) -> int:
        return len(self.classes_)

    def encode(self, y: Sequence) -> np.ndarray:
        return np.array([self.index_[v] for v in y], dtype=np.int64)

    def decode(self, idx: Sequence) -> np.ndarray:
        return self.classes_[np.asarray(idx, dtype=np.int64)]


def canonical_order(X: np.ndarray, y: Optional[np.ndarray] = None) -> np.ndarray:
    """Row order from a fixed hash of each row's feature (+ label) bytes.

    Ties (duplicate rows) are fine: their relative order is irrelevant to
    every method here, since the algorithm's output does not depend on the
    order of identical rows.
    """
    X = np.ascontiguousarray(X, dtype=np.float64)
    keys = []
    for i in range(X.shape[0]):
        h = hashlib.sha256()
        h.update(X[i].tobytes())
        if y is not None:
            h.update(np.ascontiguousarray(y[i : i + 1]).tobytes())
        keys.append(h.digest())
    return np.argsort(keys, kind="stable")


def _call_key(ctx_X: np.ndarray, ctx_y: np.ndarray, query_X: np.ndarray) -> bytes:
    """Digest of the post-canonicalisation inputs of one ``fit_predict`` call."""
    h = hashlib.sha256()
    for a in (ctx_X, ctx_y, query_X):
        a = np.ascontiguousarray(a)
        h.update(repr((a.shape, a.dtype.str)).encode())
        h.update(a.tobytes())
    return h.digest()


class Algorithm:
    """Base class for every model backend.

    Subclasses implement ``_reset_seed``, and one of
    ``_fit_predict_regression`` / ``_fit_predict_classification`` matching
    ``self.task``. This base class performs canonical reordering and seed
    reset before delegating, and nothing else is allowed to skip them when
    ``canonical`` / ``fixed`` are True (the default, "fixed" pipeline used
    everywhere except the symmetry audit's default-pipeline arm).

    With ``cache=True`` a call whose canonicalised inputs were already seen
    returns the stored ``Prediction`` instead of running the model again.
    Within one process ``fit_predict`` is deterministic, so a hit equals a
    recompute; the runner clears the memo at the start of every repeat.
    """

    task: str = "regression"

    def __init__(
        self,
        class_map: Optional[ClassMap] = None,
        canonical: bool = True,
        fixed: bool = True,
        seed: int = 0,
        quantile_levels: Sequence[float] = DEFAULT_QUANTILE_LEVELS,
        cache: bool = False,
    ) -> None:
        self.class_map = class_map
        self.canonical = canonical
        self.fixed = fixed
        self.seed = seed
        self.quantile_levels = tuple(quantile_levels)
        self.cache = cache
        self._memo: Dict[bytes, Prediction] = {}
        self.cache_hits = 0
        self.cache_misses = 0

    def clear_cache(self) -> None:
        """Drop memoised predictions; the hit/miss counters keep counting."""
        self._memo.clear()

    def fit_predict(self, ctx_X, ctx_y, query_X) -> Prediction:
        ctx_X = np.asarray(ctx_X, dtype=np.float64)
        query_X = np.asarray(query_X, dtype=np.float64)
        ctx_y = np.asarray(ctx_y)

        if self.canonical:
            order = canonical_order(ctx_X, ctx_y)
            ctx_X = ctx_X[order]
            ctx_y = ctx_y[order]

        if self.cache:
            key = _call_key(ctx_X, ctx_y, query_X)
            hit = self._memo.get(key)
            if hit is not None:
                self.cache_hits += 1
                return hit

        if self.fixed:
            self._reset_seed()

        if self.task == "classification":
            pred = self._fit_predict_classification(ctx_X, ctx_y, query_X)
        else:
            pred = self._fit_predict_regression(ctx_X, ctx_y, query_X)

        if self.cache:
            self.cache_misses += 1
            # Methods only slice or read a Prediction and never mutate it, so
            # the same object is handed back on a hit.
            self._memo[key] = pred
        return pred

    def _reset_seed(self) -> None:
        raise NotImplementedError

    def _fit_predict_regression(self, ctx_X, ctx_y, query_X) -> Prediction:
        raise NotImplementedError

    def _fit_predict_classification(self, ctx_X, ctx_y, query_X) -> Prediction:
        raise NotImplementedError
