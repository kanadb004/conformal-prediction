"""Conformal methods built on top of the algorithm wrapper A.

n = number of context rows, m = number of query rows. Every method calls
``algorithm.fit_predict`` and nothing else touches the model.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np
from sklearn.model_selection import KFold, StratifiedKFold

from .algorithm import Algorithm, ClassMap
from .scores import (
    abs_residual_score,
    aps_calibration_scores,
    aps_set,
    cqr_score,
    draw_u,
    lac_score,
    lac_set,
    split_quantile,
)


@dataclass
class RegressionResult:
    lower: np.ndarray
    upper: np.ndarray
    infinite_flags: np.ndarray = field(default=None)
    n_passes: int = 0
    missing_class_calls: int = 0  # unused for regression; kept for a uniform row

    def __post_init__(self):
        if self.infinite_flags is None:
            self.infinite_flags = np.isinf(self.lower) | np.isinf(self.upper)


@dataclass
class ClassificationResult:
    keep: np.ndarray  # (m, K) boolean
    n_passes: int = 0
    missing_class_calls: int = 0
    fold_missing_class: List[int] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Split conformal
# ---------------------------------------------------------------------------


def split_regression_residual(
    algorithm: Algorithm, ctx_X, ctx_y, cal_X, cal_y, query_X, alpha: float
) -> RegressionResult:
    pred_cal = algorithm.fit_predict(ctx_X, ctx_y, cal_X)
    scores = abs_residual_score(cal_y, pred_cal.median)
    q = split_quantile(scores, alpha)
    pred_query = algorithm.fit_predict(ctx_X, ctx_y, query_X)
    lower = pred_query.median - q
    upper = pred_query.median + q
    return RegressionResult(lower=lower, upper=upper, n_passes=2)


def split_regression_cqr(
    algorithm: Algorithm, ctx_X, ctx_y, cal_X, cal_y, query_X, alpha: float
) -> RegressionResult:
    pred_cal = algorithm.fit_predict(ctx_X, ctx_y, cal_X)
    q_lo_cal = pred_cal.quantile(alpha / 2)
    q_hi_cal = pred_cal.quantile(1 - alpha / 2)
    scores = cqr_score(cal_y, q_lo_cal, q_hi_cal)
    q = split_quantile(scores, alpha)
    pred_query = algorithm.fit_predict(ctx_X, ctx_y, query_X)
    q_lo = pred_query.quantile(alpha / 2)
    q_hi = pred_query.quantile(1 - alpha / 2)
    lower = q_lo - q
    upper = q_hi + q
    return RegressionResult(lower=lower, upper=upper, n_passes=2)


def split_classification_lac(
    algorithm: Algorithm,
    ctx_X,
    ctx_y,
    cal_X,
    cal_y,
    query_X,
    alpha: float,
    class_map: ClassMap,
) -> ClassificationResult:
    pred_cal = algorithm.fit_predict(ctx_X, ctx_y, cal_X)
    y_idx_cal = class_map.encode(cal_y)
    scores = lac_score(pred_cal.proba, y_idx_cal)
    q = split_quantile(scores, alpha)
    pred_query = algorithm.fit_predict(ctx_X, ctx_y, query_X)
    keep = lac_set(pred_query.proba, q)
    return ClassificationResult(
        keep=keep,
        n_passes=2,
        missing_class_calls=pred_cal.missing_class_calls
        + pred_query.missing_class_calls,
    )


def split_classification_aps(
    algorithm: Algorithm,
    ctx_X,
    ctx_y,
    cal_X,
    cal_y,
    query_X,
    alpha: float,
    class_map: ClassMap,
    rng: np.random.Generator,
) -> ClassificationResult:
    pred_cal = algorithm.fit_predict(ctx_X, ctx_y, cal_X)
    y_idx_cal = class_map.encode(cal_y)
    u_cal = draw_u(len(cal_y), rng)
    scores = aps_calibration_scores(pred_cal.proba, y_idx_cal, u_cal)
    q = split_quantile(scores, alpha)
    pred_query = algorithm.fit_predict(ctx_X, ctx_y, query_X)
    u_query = draw_u(query_X.shape[0], rng)
    keep = aps_set(pred_query.proba, q, u_query)
    return ClassificationResult(
        keep=keep,
        n_passes=2,
        missing_class_calls=pred_cal.missing_class_calls
        + pred_query.missing_class_calls,
    )


# ---------------------------------------------------------------------------
# Full-data regression: jackknife+ and CV+ (and cross-conformal CQR)
# ---------------------------------------------------------------------------


def _fold_pairs_jackknife(n: int) -> List[Tuple[np.ndarray, np.ndarray]]:
    idx = np.arange(n)
    return [(np.delete(idx, i), np.array([i])) for i in range(n)]


def _fold_pairs_kfold(n: int, K: int, seed: int, y=None, stratified: bool = False):
    idx = np.arange(n)
    if stratified:
        splitter = StratifiedKFold(n_splits=K, shuffle=True, random_state=seed)
        return list(splitter.split(idx, y))
    splitter = KFold(n_splits=K, shuffle=True, random_state=seed)
    return list(splitter.split(idx))


def _jackknife_cv_plus_regression(
    algorithm: Algorithm,
    ctx_X,
    ctx_y,
    query_X,
    alpha: float,
    folds: List[Tuple[np.ndarray, np.ndarray]],
) -> RegressionResult:
    n = len(ctx_y)
    m = query_X.shape[0]
    lo_vals = np.empty((n, m))
    hi_vals = np.empty((n, m))
    R = np.empty(n)
    n_passes = 0
    for train_idx, held_idx in folds:
        batch_X = np.vstack([ctx_X[held_idx], query_X])
        pred = algorithm.fit_predict(ctx_X[train_idx], ctx_y[train_idx], batch_X)
        n_passes += 1
        n_held = len(held_idx)
        mu_held = pred.median[:n_held]
        mu_query = pred.median[n_held:]
        R_fold = np.abs(ctx_y[held_idx] - mu_held)
        for j, i in enumerate(held_idx):
            R[i] = R_fold[j]
            lo_vals[i] = mu_query - R_fold[j]
            hi_vals[i] = mu_query + R_fold[j]
    lo_rank = math.floor(alpha * (n + 1))
    hi_rank = math.ceil((1 - alpha) * (n + 1))
    lower = np.empty(m)
    upper = np.empty(m)
    for j in range(m):
        if lo_rank < 1:
            lower[j] = -math.inf
        else:
            lower[j] = np.sort(lo_vals[:, j])[lo_rank - 1]
        if hi_rank > n:
            upper[j] = math.inf
        else:
            upper[j] = np.sort(hi_vals[:, j])[hi_rank - 1]
    return RegressionResult(lower=lower, upper=upper, n_passes=n_passes)


def jackknife_plus_regression(
    algorithm: Algorithm, ctx_X, ctx_y, query_X, alpha: float
) -> RegressionResult:
    n = len(ctx_y)
    return _jackknife_cv_plus_regression(
        algorithm, ctx_X, ctx_y, query_X, alpha, _fold_pairs_jackknife(n)
    )


def cv_plus_regression(
    algorithm: Algorithm, ctx_X, ctx_y, query_X, alpha: float, K: int, seed: int
) -> RegressionResult:
    n = len(ctx_y)
    folds = _fold_pairs_kfold(n, K, seed)
    return _jackknife_cv_plus_regression(algorithm, ctx_X, ctx_y, query_X, alpha, folds)


def cross_cqr_regression(
    algorithm: Algorithm, ctx_X, ctx_y, query_X, alpha: float, K: int, seed: int
) -> RegressionResult:
    n = len(ctx_y)
    m = query_X.shape[0]
    folds = _fold_pairs_kfold(n, K, seed)
    lo_vals = np.empty((n, m))
    hi_vals = np.empty((n, m))
    n_passes = 0
    for train_idx, held_idx in folds:
        batch_X = np.vstack([ctx_X[held_idx], query_X])
        pred = algorithm.fit_predict(ctx_X[train_idx], ctx_y[train_idx], batch_X)
        n_passes += 1
        n_held = len(held_idx)
        q_lo_held = pred.quantile(alpha / 2)[:n_held]
        q_hi_held = pred.quantile(1 - alpha / 2)[:n_held]
        q_lo_query = pred.quantile(alpha / 2)[n_held:]
        q_hi_query = pred.quantile(1 - alpha / 2)[n_held:]
        E_fold = cqr_score(ctx_y[held_idx], q_lo_held, q_hi_held)
        for j, i in enumerate(held_idx):
            lo_vals[i] = q_lo_query - E_fold[j]
            hi_vals[i] = q_hi_query + E_fold[j]
    lo_rank = math.floor(alpha * (n + 1))
    hi_rank = math.ceil((1 - alpha) * (n + 1))
    lower = np.empty(m)
    upper = np.empty(m)
    for j in range(m):
        lower[j] = -math.inf if lo_rank < 1 else np.sort(lo_vals[:, j])[lo_rank - 1]
        upper[j] = math.inf if hi_rank > n else np.sort(hi_vals[:, j])[hi_rank - 1]
    return RegressionResult(lower=lower, upper=upper, n_passes=n_passes)


# ---------------------------------------------------------------------------
# Full-data classification: jackknife+ / CV+ and full CP
# ---------------------------------------------------------------------------


def _jackknife_cv_plus_classification(
    algorithm: Algorithm,
    ctx_X,
    ctx_y,
    query_X,
    alpha: float,
    folds: List[Tuple[np.ndarray, np.ndarray]],
    class_map: ClassMap,
) -> ClassificationResult:
    n = len(ctx_y)
    m = query_X.shape[0]
    K_classes = class_map.n_classes
    s_i = np.empty(n)
    # scores at every query point, for every label, under the fold model that
    # held out the training point in question (same model for a whole fold).
    s_query_by_point = np.empty((n, m, K_classes))
    missing_calls = 0
    fold_missing: List[int] = []
    n_passes = 0
    for fold_idx, (train_idx, held_idx) in enumerate(folds):
        batch_X = np.vstack([ctx_X[held_idx], query_X])
        pred = algorithm.fit_predict(ctx_X[train_idx], ctx_y[train_idx], batch_X)
        n_passes += 1
        missing_calls += pred.missing_class_calls
        if pred.missing_class_calls:
            fold_missing.append(fold_idx)
        n_held = len(held_idx)
        proba_held = pred.proba[:n_held]
        proba_query = pred.proba[n_held:]
        y_idx_held = class_map.encode(ctx_y[held_idx])
        s_held = 1.0 - proba_held[np.arange(n_held), y_idx_held]
        s_query_all_labels = 1.0 - proba_query  # (m, K)
        for j, i in enumerate(held_idx):
            s_i[i] = s_held[j]
            s_query_by_point[i] = s_query_all_labels
    threshold = (1 - alpha) * (n + 1)
    keep = np.zeros((m, K_classes), dtype=bool)
    for j in range(m):
        # Keep y iff #{i : s_i < s(x, y)} < (1-alpha)(n+1): the count of
        # training scores *below* the candidate's score, not above.
        #
        # The handoff doc's literal formula (Sigma_i 1{s(x,y) < s_i}) has the
        # inequality the other way around. That direction does not match
        # mapie's CrossConformalClassifier(conformity_score="lac") (verified
        # empirically, tests/test_mapie_parity.py), and it does not match
        # the full-CP p-value rule in the same doc once rearranged: keep iff
        # p^y = (1 + #{s_i >= s_test})/(n+1) > alpha
        #   <=> #{s_i >= s_test} > alpha(n+1) - 1
        #   <=> #{s_i < s_test} < (n+1) - (alpha(n+1) - 1) = (1-alpha)(n+1),
        # i.e. counting context scores below the candidate, as used here.
        counts = np.sum(s_i[:, None] < s_query_by_point[:, j, :], axis=0)
        keep[j] = counts < threshold
    return ClassificationResult(
        keep=keep,
        n_passes=n_passes,
        missing_class_calls=missing_calls,
        fold_missing_class=fold_missing,
    )


def jackknife_plus_classification(
    algorithm: Algorithm, ctx_X, ctx_y, query_X, alpha: float, class_map: ClassMap
) -> ClassificationResult:
    n = len(ctx_y)
    return _jackknife_cv_plus_classification(
        algorithm, ctx_X, ctx_y, query_X, alpha, _fold_pairs_jackknife(n), class_map
    )


def cv_plus_classification(
    algorithm: Algorithm,
    ctx_X,
    ctx_y,
    query_X,
    alpha: float,
    K: int,
    seed: int,
    class_map: ClassMap,
) -> ClassificationResult:
    n = len(ctx_y)
    folds = _fold_pairs_kfold(n, K, seed, y=ctx_y, stratified=True)
    return _jackknife_cv_plus_classification(
        algorithm, ctx_X, ctx_y, query_X, alpha, folds, class_map
    )


def full_cp_classification(
    algorithm: Algorithm,
    ctx_X,
    ctx_y,
    query_X,
    alpha: float,
    class_map: ClassMap,
) -> Tuple[ClassificationResult, np.ndarray]:
    """Returns (ClassificationResult, planted_proba) where planted_proba is
    (m, K): the model's probability for each planted label y at each test
    point, logged for H4 regardless of the true label.
    """
    n = len(ctx_y)
    m = query_X.shape[0]
    K_classes = class_map.n_classes
    keep = np.zeros((m, K_classes), dtype=bool)
    planted_proba = np.zeros((m, K_classes))
    n_passes = 0
    for j in range(m):
        for y_idx, y in enumerate(class_map.classes_):
            aug_X = np.vstack([ctx_X, query_X[j : j + 1]])
            aug_y = np.concatenate([ctx_y, np.array([y], dtype=ctx_y.dtype)])
            pred = algorithm.fit_predict(aug_X, aug_y, aug_X)
            n_passes += 1
            y_idx_full = class_map.encode(aug_y)
            s_all = 1.0 - pred.proba[np.arange(n + 1), y_idx_full]
            s_context = s_all[:n]
            s_test = s_all[n]
            pval = (1 + np.sum(s_context >= s_test)) / (n + 1)
            keep[j, y_idx] = pval > alpha
            planted_proba[j, y_idx] = pred.proba[n, y_idx]
    result = ClassificationResult(keep=keep, n_passes=n_passes)
    return result, planted_proba
