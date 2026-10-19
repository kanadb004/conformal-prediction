"""Permuting context rows must leave fit_predict bit-identical (sklearn backend)."""
from __future__ import annotations

import numpy as np

from tfmcp.algorithm import ClassMap
from tfmcp.backends.sklearn import LogisticAlgorithm, RidgeAlgorithm


def test_canonical_order_regression_is_permutation_invariant():
    rng = np.random.default_rng(0)
    n, m = 40, 10
    ctx_X = rng.normal(size=(n, 3))
    ctx_y = ctx_X[:, 0] - 0.5 * ctx_X[:, 1] + rng.normal(scale=0.2, size=n)
    query_X = rng.normal(size=(m, 3))

    algo = RidgeAlgorithm(seed=0)
    pred_a = algo.fit_predict(ctx_X, ctx_y, query_X)

    perm = rng.permutation(n)
    pred_b = algo.fit_predict(ctx_X[perm], ctx_y[perm], query_X)

    np.testing.assert_array_equal(pred_a.median, pred_b.median)
    for level in pred_a.quantiles:
        np.testing.assert_array_equal(pred_a.quantiles[level], pred_b.quantiles[level])


def test_canonical_order_classification_is_permutation_invariant():
    rng = np.random.default_rng(1)
    n, m = 50, 10
    ctx_X = rng.normal(size=(n, 3))
    logits = ctx_X @ rng.normal(size=(3, 3))
    ctx_y = np.argmax(logits, axis=1)
    query_X = rng.normal(size=(m, 3))
    class_map = ClassMap(ctx_y)

    algo = LogisticAlgorithm(class_map=class_map, seed=0, max_iter=500)
    pred_a = algo.fit_predict(ctx_X, ctx_y, query_X)

    perm = rng.permutation(n)
    pred_b = algo.fit_predict(ctx_X[perm], ctx_y[perm], query_X)

    np.testing.assert_array_equal(pred_a.proba, pred_b.proba)


def test_canonical_order_duplicate_rows_do_not_break_ordering():
    rng = np.random.default_rng(2)
    n, m = 20, 5
    ctx_X = rng.normal(size=(n, 2))
    ctx_X[5] = ctx_X[0]  # exact duplicate feature row
    ctx_y = ctx_X[:, 0] * 2.0
    ctx_y[5] = ctx_y[0]  # exact duplicate label too, so the tie is a true tie
    query_X = rng.normal(size=(m, 2))

    algo = RidgeAlgorithm(seed=0)
    pred_a = algo.fit_predict(ctx_X, ctx_y, query_X)
    perm = rng.permutation(n)
    pred_b = algo.fit_predict(ctx_X[perm], ctx_y[perm], query_X)

    np.testing.assert_array_equal(pred_a.median, pred_b.median)
