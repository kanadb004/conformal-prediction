"""Test 2 (correctness): CV+/jackknife+ must match MAPIE 1.6, same model, same
folds.

Documented convention check (per the pilot implementation handoff, issue #2):
MAPIE's CrossConformalClassifier(conformity_score="lac").predict_set(...,
agg_scores="crossval") keeps a label y iff
    #{i : s_i < s(x, y)} < (1 - alpha)(n + 1)
i.e. counting context scores *below* the candidate's score. The literal
formula text in the handoff doc has that inequality reversed
(Sigma_i 1{s(x, y) < s_i}). That direction does not reproduce MAPIE here,
and does not match the full-CP p-value rule in the same doc once rearranged
(see the comment in tfmcp.methods._jackknife_cv_plus_classification), so
tfmcp implements the direction that matches both. This test is the
empirical half of that check; tolerances are not loosened to compensate.
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import KFold, LeaveOneOut, StratifiedKFold

from mapie.classification import CrossConformalClassifier
from mapie.regression import CrossConformalRegressor

from tfmcp import methods
from tfmcp.algorithm import ClassMap
from tfmcp.backends.sklearn import LogisticAlgorithm, RidgeAlgorithm


def _regression_data(seed: int, n: int, m: int, n_features: int = 4):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n + m, n_features))
    w = rng.normal(size=n_features)
    y = X @ w + rng.normal(scale=0.3, size=n + m)
    return X[:n], y[:n], X[n:]


def _classification_data(seed: int, n: int, m: int, n_classes: int = 3, n_features: int = 4):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n + m, n_features))
    w = rng.normal(size=(n_features, n_classes))
    logits = X @ w + rng.normal(scale=0.5, size=(n + m, n_classes))
    y = np.argmax(logits, axis=1)
    return X[:n], y[:n], X[n:]


def test_cv_plus_regression_matches_mapie():
    ctx_X, ctx_y, query_X = _regression_data(seed=0, n=60, m=20)
    K, seed, alpha = 5, 1, 0.1

    algo = RidgeAlgorithm(alpha=1.0, canonical=False, seed=0)
    ours = methods.cv_plus_regression(algo, ctx_X, ctx_y, query_X, alpha, K=K, seed=seed)

    cv = KFold(n_splits=K, shuffle=True, random_state=seed)
    mapie_reg = CrossConformalRegressor(
        estimator=Ridge(alpha=1.0), confidence_level=1 - alpha, method="plus", cv=cv
    )
    mapie_reg.fit_conformalize(ctx_X, ctx_y)
    _, bounds = mapie_reg.predict_interval(query_X)
    lo_m, hi_m = bounds[:, 0, 0], bounds[:, 1, 0]

    np.testing.assert_allclose(ours.lower, lo_m, atol=1e-8)
    np.testing.assert_allclose(ours.upper, hi_m, atol=1e-8)


def test_jackknife_plus_regression_matches_mapie():
    ctx_X, ctx_y, query_X = _regression_data(seed=2, n=40, m=15)
    alpha = 0.1

    algo = RidgeAlgorithm(alpha=1.0, canonical=False, seed=0)
    ours = methods.jackknife_plus_regression(algo, ctx_X, ctx_y, query_X, alpha)

    mapie_reg = CrossConformalRegressor(
        estimator=Ridge(alpha=1.0),
        confidence_level=1 - alpha,
        method="plus",
        cv=LeaveOneOut(),
    )
    mapie_reg.fit_conformalize(ctx_X, ctx_y)
    _, bounds = mapie_reg.predict_interval(query_X)
    lo_m, hi_m = bounds[:, 0, 0], bounds[:, 1, 0]

    np.testing.assert_allclose(ours.lower, lo_m, atol=1e-8)
    np.testing.assert_allclose(ours.upper, hi_m, atol=1e-8)


def test_cv_plus_classification_matches_mapie_lac():
    ctx_X, ctx_y, query_X = _classification_data(seed=3, n=60, m=20)
    K, seed, alpha = 5, 7, 0.1
    class_map = ClassMap(ctx_y)

    algo = LogisticAlgorithm(class_map=class_map, canonical=False, seed=0, max_iter=1000)
    ours = methods.cv_plus_classification(
        algo, ctx_X, ctx_y, query_X, alpha, K=K, seed=seed, class_map=class_map
    )

    cv = StratifiedKFold(n_splits=K, shuffle=True, random_state=seed)
    mapie_clf = CrossConformalClassifier(
        estimator=LogisticRegression(max_iter=1000, random_state=0),
        confidence_level=1 - alpha,
        conformity_score="lac",
        cv=cv,
    )
    mapie_clf.fit_conformalize(ctx_X, ctx_y)
    _, pred_set = mapie_clf.predict_set(query_X, agg_scores="crossval")
    keep_mapie = pred_set[:, :, 0]

    np.testing.assert_array_equal(ours.keep, keep_mapie)


def test_jackknife_plus_classification_matches_mapie_lac():
    ctx_X, ctx_y, query_X = _classification_data(seed=3, n=30, m=20)
    alpha = 0.1
    class_map = ClassMap(ctx_y)

    algo = LogisticAlgorithm(class_map=class_map, canonical=False, seed=0, max_iter=1000)
    ours = methods.jackknife_plus_classification(
        algo, ctx_X, ctx_y, query_X, alpha, class_map
    )

    mapie_clf = CrossConformalClassifier(
        estimator=LogisticRegression(max_iter=1000, random_state=0),
        confidence_level=1 - alpha,
        conformity_score="lac",
        cv=LeaveOneOut(),
    )
    mapie_clf.fit_conformalize(ctx_X, ctx_y)
    _, pred_set = mapie_clf.predict_set(query_X, agg_scores="crossval")
    keep_mapie = pred_set[:, :, 0]

    np.testing.assert_array_equal(ours.keep, keep_mapie)
