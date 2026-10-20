"""Issue #5 acceptance: fit_predict works for TabPFN-3.5/TabICLv2 on CPU at
small n, with correct shapes, probabilities summing to 1, and monotone
quantiles. Runs only where tabpfn/tabicl are importable (Colab); see
tests/conftest.py. TabPFN cases skip individually until a TABPFN_TOKEN is
available (docs/environment.md: license-gated, not yet obtained).
"""
import os

import numpy as np
import pytest

from tfmcp.algorithm import ClassMap

pytestmark = pytest.mark.gpu

N_CTX = 50
N_QUERY = 10


def _synthetic_regression(seed=0):
    rng = np.random.RandomState(seed)
    X = rng.randn(N_CTX + N_QUERY, 5)
    y = np.sin(X[:, 0]) + X[:, 1] ** 2 + 0.1 * rng.randn(N_CTX + N_QUERY)
    return X[:N_CTX], y[:N_CTX], X[N_CTX:]


def _synthetic_classification(seed=0):
    rng = np.random.RandomState(seed)
    X = rng.randn(N_CTX + N_QUERY, 5)
    y = rng.randint(0, 3, size=N_CTX + N_QUERY)
    return X[:N_CTX], y[:N_CTX], X[N_CTX:]


def _assert_quantiles_monotone(pred):
    levels = sorted(pred.quantiles)
    stacked = np.stack([pred.quantiles[lvl] for lvl in levels], axis=1)
    assert np.all(np.diff(stacked, axis=1) >= -1e-8)


def _skip_tabpfn_if_no_token(backend):
    if backend == "tabpfn" and "TABPFN_TOKEN" not in os.environ:
        pytest.skip("TABPFN_TOKEN not set: TabPFN fit is blocked on license acceptance")


@pytest.mark.parametrize("backend", ["tabicl", "tabpfn"])
def test_regression_fit_predict(backend):
    _skip_tabpfn_if_no_token(backend)
    from tfmcp.backends import get_algorithm

    ctx_X, ctx_y, query_X = _synthetic_regression()
    n_estimators = 2 if backend == "tabicl" else None
    algo = get_algorithm(backend, "regression", device="cpu", n_estimators=n_estimators)
    pred = algo.fit_predict(ctx_X, ctx_y, query_X)

    assert pred.median.shape == (N_QUERY,)
    for arr in pred.quantiles.values():
        assert arr.shape == (N_QUERY,)
    _assert_quantiles_monotone(pred)


@pytest.mark.parametrize("backend", ["tabicl", "tabpfn"])
def test_classification_fit_predict(backend):
    _skip_tabpfn_if_no_token(backend)
    from tfmcp.backends import get_algorithm

    ctx_X, ctx_y, query_X = _synthetic_classification()
    class_map = ClassMap(ctx_y)
    n_estimators = 2 if backend == "tabicl" else None
    algo = get_algorithm(
        backend, "classification", class_map=class_map, device="cpu", n_estimators=n_estimators
    )
    pred = algo.fit_predict(ctx_X, ctx_y, query_X)

    assert pred.proba.shape == (N_QUERY, class_map.n_classes)
    np.testing.assert_allclose(pred.proba.sum(axis=1), 1.0, atol=1e-5)
