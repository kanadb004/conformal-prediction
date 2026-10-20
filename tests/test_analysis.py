"""Issue #8 acceptance: fake result files with known effects (R=0.2 dataset,
R=0.0 dataset, coverage-failure dataset) must drive the mechanical decision
to the hand-derived outcome."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tfmcp import analysis

N = 50
ALPHA = 0.10
MODEL = analysis.PRIMARY_MODEL
REPEATS = range(5)

SPLIT_VARIANTS = [("residual", 0.2), ("residual", 0.3), ("cqr", 0.5)]
FULL_VARIANTS = [("jackknife_plus", "residual", None), ("cv_plus", "residual", 10), ("cross_cqr", "cqr", 10)]


def _row(dataset, method, score, split_ratio, cv_k, repeat, width, coverage, alpha=ALPHA, n=N):
    return {
        "dataset": dataset, "model": MODEL, "task": "regression", "n": n,
        "repeat": repeat, "alpha": alpha, "method": method, "score": score,
        "split_ratio": split_ratio, "cv_k": cv_k, "coverage": coverage, "mean_width": width,
    }


def _build_dataset(
    dataset: str, best_full_width: float, split_width: float, coverage: float, rng: np.random.Generator,
) -> pd.DataFrame:
    """One (dataset, n, model, alpha) cell: a split pool whose best variant
    has ``split_width``, and a full-data pool whose best variant (always
    jackknife_plus here) has ``best_full_width``. Other variants in each
    pool are deliberately worse, so best-of-pool selection is unambiguous.
    Tiny per-repeat jitter keeps the bootstrap well-defined without moving
    the median.
    """
    rows = []
    for r in REPEATS:
        jitter = rng.normal(scale=1e-4)
        for i, (score, ratio) in enumerate(SPLIT_VARIANTS):
            width = split_width + jitter if i == 0 else split_width + 0.5 + jitter
            rows.append(_row(dataset, "split", score, ratio, None, r, width, coverage))
        for i, (method, score, cv_k) in enumerate(FULL_VARIANTS):
            width = best_full_width + jitter if i == 0 else best_full_width + 0.5 + jitter
            rows.append(_row(dataset, method, score, None, cv_k, r, width, coverage))
    return pd.DataFrame(rows)


def test_decide_outcome_go_efficiency_on_strong_effect():
    rng = np.random.default_rng(0)
    df = _build_dataset("reg_strong", best_full_width=0.8, split_width=1.0, coverage=0.9, rng=rng)

    result = analysis.decide_outcome(df)

    assert result["h1"]["task_pass"] == {"regression": True}
    assert result["outcome"] == "GO-efficiency"
    assert result["scope"] == ["regression"]
    assert result["borderline"] == []


def test_decide_outcome_pivot_on_null_effect():
    rng = np.random.default_rng(1)
    df = _build_dataset("reg_null", best_full_width=1.0, split_width=1.0, coverage=0.9, rng=rng)

    result = analysis.decide_outcome(df)

    assert result["h1"]["task_pass"] == {"regression": False}
    assert result["outcome"] == "PIVOT"
    assert result["scope"] == []


def test_decide_outcome_stop_on_coverage_failure():
    rng = np.random.default_rng(2)
    # R = 0.2 here too, to show the coverage failure -- not the (otherwise
    # passing) efficiency result -- is what drives the outcome.
    df = _build_dataset("reg_bad_coverage", best_full_width=0.8, split_width=1.0, coverage=0.70, rng=rng)

    result = analysis.decide_outcome(df)

    assert result["h2"]["failing_datasets"] == ["reg_bad_coverage"]
    assert result["h2"]["passed"] is False
    assert result["outcome"] == "STOP"
    assert result["h1"] is None


def test_decide_outcome_go_strong_when_symmetry_material():
    rng = np.random.default_rng(3)
    df = _build_dataset("reg_strong", best_full_width=0.8, split_width=1.0, coverage=0.9, rng=rng)

    result = analysis.decide_outcome(df, h3_summary={"material_asymmetry": True})

    assert result["outcome"] == "GO-strong"


def test_decide_outcome_borderline_flag():
    rng = np.random.default_rng(4)
    # R = 0.07: below the 0.10 go threshold but inside the pre-registered
    # borderline band [0.05, 0.10), so H1 still fails but the flag is set.
    df = _build_dataset("reg_borderline", best_full_width=0.93, split_width=1.0, coverage=0.9, rng=rng)

    result = analysis.decide_outcome(df)

    assert result["outcome"] == "PIVOT"
    assert result["borderline"] == ["reg_borderline"]


def test_best_variant_per_repeat_picks_lowest_median_width():
    rng = np.random.default_rng(5)
    df = _build_dataset("reg_strong", best_full_width=0.8, split_width=1.0, coverage=0.9, rng=rng)

    split_vals = analysis.best_variant_per_repeat(df, "regression", "split")
    full_vals = analysis.best_variant_per_repeat(df, "regression", "full")

    assert set(split_vals.index) == set(REPEATS)
    assert split_vals.median() == pytest.approx(1.0, abs=1e-3)
    assert full_vals.median() == pytest.approx(0.8, abs=1e-3)


def test_paired_R_per_repeat_matches_hand_derived_value():
    rng = np.random.default_rng(6)
    df = _build_dataset("reg_strong", best_full_width=0.8, split_width=1.0, coverage=0.9, rng=rng)

    R = analysis.paired_R_per_repeat(df, "regression")

    assert R.median() == pytest.approx(0.2, abs=1e-3)


def test_h2_outcome_requires_at_least_seven_of_eight_datasets():
    rng = np.random.default_rng(7)
    good = [_build_dataset(f"d{i}", 0.8, 1.0, 0.9, rng) for i in range(7)]
    bad = _build_dataset("d7", 0.8, 1.0, 0.70, rng)
    df = pd.concat(good + [bad], ignore_index=True)

    h2 = analysis.h2_outcome(df)

    assert h2["failing_datasets"] == ["d7"]
    assert h2["passed"] is True  # 7/8 datasets pass, meeting the >=7-of-8 rule
