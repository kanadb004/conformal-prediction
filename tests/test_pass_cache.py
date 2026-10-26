"""Issue #20: the forward-pass cache is exact and brings the pass count down to the
pre-registered budget (alpha levels and shared folds reuse the same calls)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from tfmcp import runner
from tfmcp.algorithm import ClassMap
from tfmcp.backends.sklearn import LogisticAlgorithm, RidgeAlgorithm

N = 20
M_TEST = 15
DROPPED = ["wall_seconds", "passes_executed"]


def _cfg(**over):
    cfg = {
        "alpha_levels": [0.05, 0.10, 0.20],
        "split_ratios": [0.2, 0.3, 0.5],
        "cv_k_levels": [5, 10],
        "cross_cqr_k": 10,
        "icj_plus_max_n": N,
        "full_cp": {"n_levels": [N], "repeats": 1, "m_test_points": 3},
    }
    cfg.update(over)
    return cfg


def _regression_data(seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(N + M_TEST, 3))
    y = X[:, 0] + 0.3 * rng.normal(size=N + M_TEST)
    return X[:N], y[:N], X[N:], y[N:]


def _classification_data(seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(N + M_TEST, 3))
    y = (X[:, 0] + 0.5 * rng.normal(size=N + M_TEST) > 0).astype(int)
    y[:N] = np.arange(N) % 2  # balanced context, so stratified K=10 works at n=20
    return X[:N], y[:N], X[N:], y[N:], ClassMap(y)


def _meta():
    return runner.run_meta("cpu")


def _regression_run(cache, cfg):
    X, y, Xq, yq = _regression_data()
    algo = RidgeAlgorithm(seed=0, cache=cache)
    return runner.run_main_repeat(algo, "regression", X, y, Xq, yq, cfg, N, 3, _meta(), "toy", "ridge")


def _classification_run(cache, cfg):
    X, y, Xq, yq, cm = _classification_data()
    algo = LogisticAlgorithm(class_map=cm, seed=0, max_iter=500, cache=cache)
    return runner.run_main_repeat(
        algo, "classification", X, y, Xq, yq, cfg, N, 3, _meta(), "toy", "logistic",
        class_map=cm, rng=np.random.default_rng(3),
    )


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize("run", [_regression_run, _classification_run])
def test_main_repeat_cache_on_equals_off(run):
    cfg = _cfg()
    on, off = run(True, cfg), run(False, cfg)
    assert_frame_equal(on.drop(columns=DROPPED), off.drop(columns=DROPPED), check_exact=True)


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_full_cp_cache_on_equals_off():
    cfg = _cfg()
    X, y, Xq, yq, cm = _classification_data()

    def run(cache):
        algo = LogisticAlgorithm(class_map=cm, seed=0, max_iter=500, cache=cache)
        return runner.run_full_cp_repeat(algo, X, y, Xq[:3], yq[:3], cm, cfg, N, 3, _meta(), "toy", "logistic")

    (rows_on, h4_on), (rows_off, h4_off) = run(True), run(False)
    assert_frame_equal(rows_on.drop(columns=DROPPED), rows_off.drop(columns=DROPPED), check_exact=True)
    assert_frame_equal(h4_on, h4_off, check_exact=True)
    # 3 test points x 2 classes, shared by the 3 alphas; uncached it is 3x that.
    assert set(rows_on["passes_executed"]) == {6}
    assert set(rows_off["passes_executed"]) == {18}
    assert set(rows_on["n_passes"]) == set(rows_off["n_passes"]) == {6}


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize("run", [_regression_run, _classification_run])
def test_passes_executed_matches_unique_pass_formula(run):
    cfg = _cfg(forward_pass_cache=True)
    on = run(True, cfg)
    task = on["task"].iloc[0]
    expected = 6 + 5 + 10 + N  # 2 calls x 3 ratios, CV5, CV10 (= cross-CQR folds), ICJ+
    assert set(on["passes_executed"]) == {expected}
    assert runner.count_passes_main(task, N, cfg, include_jackknife=True) == expected
    assert runner.count_passes_main(task, N, cfg, include_jackknife=False) == expected - N
    # Logical passes are unchanged and sum over all methods and alphas.
    off = run(False, _cfg())
    assert set(off["passes_executed"]) == {off["n_passes"].sum()}
    assert on["n_passes"].sum() == off["n_passes"].sum()


def test_count_passes_full_cp_with_cache():
    assert runner.count_passes_full_cp(4, 20, 3) == 240
    assert runner.count_passes_full_cp(4, 20, 3, forward_pass_cache=True) == 80


def test_hit_still_canonicalises_row_order():
    X, y, Xq, _ = _regression_data()
    algo = RidgeAlgorithm(seed=0, cache=True)
    first = algo.fit_predict(X, y, Xq)
    perm = np.random.default_rng(1).permutation(N)
    again = algo.fit_predict(X[perm], y[perm], Xq)
    assert again is first
    assert (algo.cache_hits, algo.cache_misses) == (1, 1)
    algo.clear_cache()
    assert algo.fit_predict(X, y, Xq) is not first
    assert algo.cache_misses == 2


def test_cache_off_by_default_never_memoises():
    X, y, Xq, _ = _regression_data()
    algo = RidgeAlgorithm(seed=0)
    assert algo.fit_predict(X, y, Xq) is not algo.fit_predict(X, y, Xq)
    assert (algo.cache_hits, algo.cache_misses) == (0, 0)


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_cv_k_larger_than_every_class_is_skipped():
    """LED at n=50: 10 classes, ~5 rows each, so stratified K=10 is impossible.
    The repeat still runs and only K=5 CV+ rows are produced."""
    n, n_classes = 50, 10
    rng = np.random.default_rng(0)
    X = rng.normal(size=(n + M_TEST, 3))
    y = np.arange(n + M_TEST) % n_classes
    cm = ClassMap(y)
    algo = LogisticAlgorithm(class_map=cm, seed=0, max_iter=200, cache=True)
    cfg = _cfg(icj_plus_max_n=0, alpha_levels=[0.10], split_ratios=[0.2])
    df = runner.run_main_repeat(
        algo, "classification", X[:n], y[:n], X[n:], y[n:], cfg, n, 0, _meta(), "toy", "logistic",
        class_map=cm, rng=np.random.default_rng(0),
    )
    cv = df[df.method == "cv_plus"]
    assert sorted(cv.cv_k.unique()) == [5]
    assert len(cv) == 1
