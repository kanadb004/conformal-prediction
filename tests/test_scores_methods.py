"""Unit tests: hand-computed tiny examples for every rank formula, including
the infinite-interval edge cases.
"""
from __future__ import annotations

import math

import numpy as np

from tfmcp.scores import (
    abs_residual_score,
    aps_calibration_scores,
    aps_set,
    cqr_score,
    lac_score,
    lac_set,
    split_quantile,
    split_quantile_rank,
)


def test_split_quantile_rank_hand_example():
    # n_cal = 9, alpha = 0.1 -> k = ceil(0.9 * 10) = 9 (the maximum, not infinite).
    assert split_quantile_rank(9, 0.10) == 9
    scores = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9], dtype=float)
    assert split_quantile(scores, 0.10) == 9.0


def test_split_quantile_infinite_at_n_cal_8_alpha_010():
    # Per the pilot plan: intervals become infinite when n_cal <= 8 at alpha=0.10.
    scores = np.arange(1, 9, dtype=float)  # n_cal = 8
    assert split_quantile_rank(8, 0.10) == math.ceil(0.9 * 9) == 9
    assert math.isinf(split_quantile(scores, 0.10))


def test_split_quantile_infinite_at_n_cal_18_alpha_005():
    # Per the pilot plan: intervals become infinite when n_cal <= 18 at alpha=0.05.
    scores = np.arange(1, 19, dtype=float)  # n_cal = 18
    assert split_quantile_rank(18, 0.05) == math.ceil(0.95 * 19) == 19
    assert math.isinf(split_quantile(scores, 0.05))


def test_split_quantile_finite_just_above_the_infinite_boundary():
    scores = np.arange(1, 20, dtype=float)  # n_cal = 19, alpha = 0.05
    k = split_quantile_rank(19, 0.05)
    assert k == math.ceil(0.95 * 20) == 19
    assert not math.isinf(split_quantile(scores, 0.05))
    assert split_quantile(scores, 0.05) == scores[k - 1] == 19.0


def test_abs_residual_score_hand_example():
    y = np.array([1.0, 2.0, 5.0])
    pred = np.array([1.5, 2.5, 3.0])
    np.testing.assert_allclose(abs_residual_score(y, pred), [0.5, 0.5, 2.0])


def test_cqr_score_hand_example():
    y = np.array([0.0, 5.0, 10.0])
    q_lo = np.array([1.0, 1.0, 1.0])
    q_hi = np.array([4.0, 4.0, 4.0])
    # below interval: lo - y = 1; inside: 0 (clipped by max with y-hi=1 -> 1? check)
    # (0,1,4): max(1-0, 0-4) = max(1,-4) = 1
    # (5,1,4): max(1-5, 5-4) = max(-4,1) = 1
    # (10,1,4): max(1-10, 10-4) = max(-9,6) = 6
    np.testing.assert_allclose(cqr_score(y, q_lo, q_hi), [1.0, 1.0, 6.0])


def test_lac_score_and_set_hand_example():
    proba = np.array([[0.7, 0.2, 0.1], [0.3, 0.3, 0.4]])
    y_idx = np.array([0, 2])
    scores = lac_score(proba, y_idx)
    np.testing.assert_allclose(scores, [0.3, 0.6])
    # q = 0.35 -> keep y iff p_y >= 0.65
    keep = lac_set(proba, q=0.35)
    np.testing.assert_array_equal(keep, [[True, False, False], [False, False, False]])
    # Ties kept conservatively: q exactly equal to 1 - p_y keeps the label.
    keep_tie = lac_set(proba, q=0.3)
    assert keep_tie[0, 0]


def test_lac_set_infinite_q_keeps_everything():
    proba = np.array([[0.7, 0.2, 0.1]])
    keep = lac_set(proba, q=math.inf)
    assert keep.all()


def test_aps_calibration_score_hand_example():
    # Single row: probabilities [0.5, 0.3, 0.2], true label index 1 (p=0.3).
    # Classes ranked above label 1 (desc order: 0, 1, 2): cumulative before = 0.5.
    proba = np.array([[0.5, 0.3, 0.2]])
    y_idx = np.array([1])
    u = np.array([0.0])  # u=0 isolates the deterministic "before" term
    score = aps_calibration_scores(proba, y_idx, u)
    np.testing.assert_allclose(score, [0.5])
    u_full = np.array([1.0])  # u=1 adds the full probability of the true label
    score_full = aps_calibration_scores(proba, y_idx, u_full)
    np.testing.assert_allclose(score_full, [0.8])


def test_aps_set_hand_example():
    proba = np.array([[0.5, 0.3, 0.2]])
    u = np.array([1.0])  # deterministic: include each label's full probability
    # score(y) = cum_before(y) + u*p_y: label 0 -> 0 + 0.5 = 0.5 (kept, <= 0.5);
    # label 1 -> 0.5 + 0.3 = 0.8 (excluded); label 2 -> 0.8 + 0.2 = 1.0 (excluded).
    keep = aps_set(proba, q=0.5, u=u)
    np.testing.assert_array_equal(keep, [[True, False, False]])


def test_aps_set_infinite_q_keeps_everything():
    proba = np.array([[0.5, 0.3, 0.2]])
    keep = aps_set(proba, q=math.inf, u=np.array([0.5]))
    assert keep.all()
