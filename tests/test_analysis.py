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


def _row(dataset, method, score, split_ratio, cv_k, repeat, width, coverage, alpha=ALPHA, n=N, model=MODEL):
    return {
        "dataset": dataset, "model": model, "task": "regression", "n": n,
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


def test_h2_flags_one_undercovering_method_that_the_pooled_mean_hides():
    # Everything covers at 0.90 except ICJ+ at 0.80. Hand-derived pooled mean
    # over the six variants is (5 * 0.90 + 0.80) / 6 = 0.8833 >= 0.88, so the
    # old pooled rule passed this dataset; the per-cell rule must fail it.
    rng = np.random.default_rng(8)
    df = _build_dataset("d", 0.8, 1.0, 0.90, rng)
    df.loc[df["method"] == "jackknife_plus", "coverage"] = 0.80
    assert df["coverage"].mean() == pytest.approx(0.8833, abs=1e-3)
    assert df["coverage"].mean() >= 1 - ALPHA - analysis.H2_COVERAGE_SLACK

    h2 = analysis.h2_outcome(df)

    assert h2["failing_datasets"] == ["d"]
    (cell,) = h2["failing_cells"]
    assert cell["method"] == "jackknife_plus"
    assert cell["mean_coverage"] == pytest.approx(0.80)
    assert cell["threshold"] == pytest.approx(0.88)
    assert cell["n_repeats"] == len(REPEATS)
    assert cell["ci_lo"] <= cell["mean_coverage"] <= cell["ci_hi"]


def test_h2_does_not_pool_models():
    # Split covers at 0.95 for TabPFN and 0.85 for TabICL: pooled over both
    # models that is 0.90 and passes, but the TabICL cells are below 0.88.
    rng = np.random.default_rng(9)
    good = _build_dataset("d", 0.8, 1.0, 0.95, rng)
    bad = _build_dataset("d", 0.8, 1.0, 0.95, rng).assign(model="tabicl")
    bad.loc[bad["method"] == "split", "coverage"] = 0.85
    df = pd.concat([good, bad], ignore_index=True)

    h2 = analysis.h2_outcome(df)

    assert {c["model"] for c in h2["failing_cells"]} == {"tabicl"}
    assert {c["method"] for c in h2["failing_cells"]} == {"split"}
    assert len(h2["failing_cells"]) == 3  # one per split ratio / score variant
    assert df[df["method"] == "split"]["coverage"].mean() == pytest.approx(0.90)  # pooled: passes


# ---------------------------------------------------------------------------
# Lite-shaped grid: TabPFN at n=50 (with ICJ+) and n=100 (no ICJ+), TabICL at
# n=50 only. Four regression datasets, hand-derived R per (dataset, n).
# ---------------------------------------------------------------------------


def _build_lite_dataset(dataset: str, r50: float, r100: float, rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    for r in REPEATS:
        jitter = rng.normal(scale=1e-4)
        for model in (MODEL, "tabicl"):
            # TabICL gets R = 0 everywhere it exists, so any leakage into the
            # TabPFN-based H1 result would show up as a wrong median R.
            full50 = (1 - r50) if model == MODEL else 1.0
            for i, (score, ratio) in enumerate(SPLIT_VARIANTS):
                rows.append(_row(dataset, "split", score, ratio, None, r, 1.0 + 0.5 * (i > 0) + jitter, 0.9, model=model))
            for i, (method, score, cv_k) in enumerate(FULL_VARIANTS):
                rows.append(_row(dataset, method, score, None, cv_k, r, full50 + 0.5 * (i > 0) + jitter, 0.9, model=model))
        # n=100: no jackknife_plus row, so CV+ K=10 is the best full-data variant
        for i, (score, ratio) in enumerate(SPLIT_VARIANTS):
            rows.append(_row(dataset, "split", score, ratio, None, r, 1.0 + 0.5 * (i > 0) + jitter, 0.9, n=100))
        for i, (method, score, cv_k) in enumerate(FULL_VARIANTS[1:]):
            rows.append(_row(dataset, method, score, None, cv_k, r, (1 - r100) + 0.5 * i + jitter, 0.9, n=100))
    return pd.DataFrame(rows)


def test_lite_grid_h1_takes_the_better_n_and_ignores_tabicl():
    rng = np.random.default_rng(10)
    df = pd.concat([
        _build_lite_dataset("a", r50=0.2, r100=0.0, rng=rng),
        _build_lite_dataset("b", r50=0.2, r100=0.0, rng=rng),
        _build_lite_dataset("c", r50=0.0, r100=0.2, rng=rng),  # only n=100 clears 0.10
        _build_lite_dataset("d", r50=0.0, r100=0.0, rng=rng),
    ], ignore_index=True)

    results = analysis.h1_dataset_results(df)

    assert results["a"]["n"] == 50 and results["a"]["median_R"] == pytest.approx(0.2, abs=1e-3)
    assert results["c"]["n"] == 100 and results["c"]["median_R"] == pytest.approx(0.2, abs=1e-3)
    assert results["d"]["median_R"] == pytest.approx(0.0, abs=1e-3)

    outcome = analysis.decide_outcome(df)

    # 3 of 4 regression datasets reach R >= 0.10 -> H1 passes for regression
    assert outcome["h2"]["passed"] is True
    assert outcome["h1"]["task_pass"] == {"regression": True}
    assert outcome["outcome"] == "GO-efficiency"
    assert outcome["scope"] == ["regression"]


def test_lite_grid_h2_covers_tabicl_cells_too():
    rng = np.random.default_rng(11)
    df = _build_lite_dataset("a", r50=0.2, r100=0.2, rng=rng)
    df.loc[(df["model"] == "tabicl") & (df["method"] == "cv_plus"), "coverage"] = 0.70

    h2 = analysis.h2_outcome(df)

    assert {(c["model"], c["n"], c["method"]) for c in h2["failing_cells"]} == {("tabicl", 50, "cv_plus")}


# ---------------------------------------------------------------------------
# H4
# ---------------------------------------------------------------------------


def _h4_frames(wrong_proba: dict, full_excess: dict, icjp_excess: dict):
    """One row per (dataset, repeat); h4 rows carry two wrong labels per
    dataset. Distractors that must be ignored: a true-label row, an alpha
    = 0.05 row, and an extra ICJ+ repeat (2) with no full-CP counterpart."""
    main, full_cp, h4 = [], [], []
    for d in wrong_proba:
        for r in (0, 1):
            full_cp.append({"dataset": d, "model": MODEL, "n": 50, "repeat": r, "alpha": ALPHA,
                            "method": "full_cp", "score": "lac", "mean_excess_size": full_excess[d]})
        for r in (0, 1, 2):
            main.append({"dataset": d, "model": MODEL, "task": "classification", "n": 50, "repeat": r,
                         "alpha": ALPHA, "method": "jackknife_plus", "score": "lac",
                         "mean_excess_size": icjp_excess[d] if r < 2 else 100.0})
        for p in wrong_proba[d]:
            h4.append({"dataset": d, "model": MODEL, "n": 50, "repeat": 0, "alpha": ALPHA,
                       "test_idx": 0, "planted_label": "x", "planted_proba": p, "is_true_label": False})
        h4.append({"dataset": d, "model": MODEL, "n": 50, "repeat": 0, "alpha": ALPHA,
                   "test_idx": 0, "planted_label": "y", "planted_proba": 0.99, "is_true_label": True})
        h4.append({"dataset": d, "model": MODEL, "n": 50, "repeat": 0, "alpha": 0.05,
                   "test_idx": 0, "planted_label": "x", "planted_proba": 0.0, "is_true_label": False})
    return pd.DataFrame(main), pd.DataFrame(full_cp), pd.DataFrame(h4)


def test_h4_summary_hand_derived_not_confirmed():
    # d1: wrong proba mean 0.7, excess 2.0 vs 1.0 (x2); d2: 0.4, 1.0 vs 1.0 (x1).
    # Overall: proba (0.7 + 0.4) / 2 = 0.55 (>= 0.5), excess (2 + 1) / (1 + 1) = x1.5 (< 2).
    main, full_cp, h4 = _h4_frames(
        {"d1": [0.6, 0.8], "d2": [0.3, 0.5]}, {"d1": 2.0, "d2": 1.0}, {"d1": 1.0, "d2": 1.0},
    )

    h4s = analysis.h4_summary(main, full_cp, h4)

    by_dataset = {r["dataset"]: r for r in h4s["per_dataset"]}
    assert by_dataset["d1"]["mean_wrong_proba"] == pytest.approx(0.7)
    assert by_dataset["d1"]["n_shared_repeats"] == 2  # repeat 2 has no full-CP file
    assert by_dataset["d1"]["icjp_excess"] == pytest.approx(1.0)  # the 100.0 distractor is excluded
    assert h4s["mean_wrong_proba"] == pytest.approx(0.55)
    assert h4s["excess_ratio"] == pytest.approx(1.5)
    assert h4s["confirmed"] is False


def test_h4_summary_confirmed_when_both_thresholds_met():
    # proba (0.7 + 0.5) / 2 = 0.6; excess (4 + 2) / (1 + 1) = x3
    main, full_cp, h4 = _h4_frames(
        {"d1": [0.6, 0.8], "d2": [0.5, 0.5]}, {"d1": 4.0, "d2": 2.0}, {"d1": 1.0, "d2": 1.0},
    )

    h4s = analysis.h4_summary(main, full_cp, h4)

    assert h4s["mean_wrong_proba"] == pytest.approx(0.6)
    assert h4s["excess_ratio"] == pytest.approx(3.0)
    assert h4s["confirmed"] is True
