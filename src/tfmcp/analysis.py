"""Issue #8: best-of-pool, paired R_r, bootstrap CIs, and the H1/H2 decision
inputs, over result rows shaped like ``runner.run_main_repeat``'s output.

Every function here takes rows already narrowed to one (dataset, n, model,
alpha) cell unless noted otherwise -- the grid-level grouping (across
datasets, n, alpha) lives in the H1/H2 helpers and in ``decide_outcome``.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

EFFICIENCY_METRIC = {"regression": "mean_width", "classification": "mean_excess_size"}

PRIMARY_MODEL = "tabpfn"
PRIMARY_ALPHA = 0.10
H1_N_LEVELS = (50, 100)
H1_THRESHOLD = 0.10
H1_BORDERLINE_LO = 0.05
H1_MIN_FRACTION = 3 / 4  # ">=3 of 4 datasets of a task type"
H2_COVERAGE_SLACK = 0.02
H2_MIN_FRACTION = 7 / 8  # ">=7 of 8 datasets"

_VARIANT_KEY_COLS = ["method", "score", "split_ratio", "cv_k"]


# ---------------------------------------------------------------------------
# Best-of-pool and paired R_r
# ---------------------------------------------------------------------------


def select_pool(df: pd.DataFrame, task: str, pool: str) -> pd.DataFrame:
    """Rows belonging to the split pool or the full-data pool, pre-registered:

    split pool = 3 ratios x scores (+ split CQR for regression);
    full-data pool = ICJ+, CV+ K=10, cross-conformal CQR (regression) or
    ICJ+, CV+ K=10 (classification -- full CP is its own separate pool,
    evaluated on a different test set, and feeds H4 rather than H1).
    """
    if pool == "split":
        return df[df["method"] == "split"]
    if pool == "full":
        is_icj = df["method"] == "jackknife_plus"
        is_cv10 = (df["method"] == "cv_plus") & (df["cv_k"] == 10)
        if task == "regression":
            mask = is_icj | is_cv10 | (df["method"] == "cross_cqr")
        else:
            mask = is_icj | is_cv10
        return df[mask]
    raise ValueError(f"unknown pool {pool!r}")


def _variant_mask(sub: pd.DataFrame, key: tuple) -> pd.Series:
    mask = pd.Series(True, index=sub.index)
    for col, val in zip(_VARIANT_KEY_COLS, key):
        if pd.isna(val):
            mask &= sub[col].isna()
        else:
            mask &= sub[col] == val
    return mask


def best_variant_per_repeat(df: pd.DataFrame, task: str, pool: str) -> pd.Series:
    """Metric values indexed by repeat for the pool's best variant (lowest
    median metric over repeats), for rows already narrowed to one
    (dataset, n, model, alpha) cell.
    """
    metric = EFFICIENCY_METRIC[task]
    sub = select_pool(df, task, pool)
    if sub.empty:
        raise ValueError(f"empty {pool!r} pool for task {task!r}")
    medians = sub.groupby(_VARIANT_KEY_COLS, dropna=False)[metric].median()
    best_key = medians.idxmin()
    best = sub[_variant_mask(sub, best_key)]
    return best.set_index("repeat")[metric]


def paired_R_per_repeat(df: pd.DataFrame, task: str) -> pd.Series:
    """R_r = 1 - M_r(best full-data) / M_r(best split), per repeat, for rows
    already narrowed to one (dataset, n, model, alpha) cell. Both arms use
    the same repeat's subsample and test rows, so this is a paired series.
    """
    split_vals = best_variant_per_repeat(df, task, "split")
    full_vals = best_variant_per_repeat(df, task, "full")
    repeats = sorted(set(split_vals.index) & set(full_vals.index))
    if not repeats:
        raise ValueError("no repeats shared between the split and full-data pools")
    split_vals = split_vals.loc[repeats]
    full_vals = full_vals.loc[repeats]
    return 1 - full_vals / split_vals


# ---------------------------------------------------------------------------
# Bootstrap CIs
# ---------------------------------------------------------------------------


def bootstrap_ci(
    values, statistic=np.median, n_resamples: int = 2000, seed: int = 0, alpha: float = 0.05,
) -> tuple:
    """A 2,000-resample bootstrap CI (resampling over repeats, with
    replacement), per the plan's "2,000 bootstrap resamples of repeats"."""
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    n = len(values)
    boots = np.empty(n_resamples)
    for b in range(n_resamples):
        sample = values[rng.integers(0, n, size=n)]
        boots[b] = statistic(sample)
    lo, hi = np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def median_R_with_ci(df: pd.DataFrame, task: str, n_resamples: int = 2000, seed: int = 0) -> dict:
    R = paired_R_per_repeat(df, task)
    lo, hi = bootstrap_ci(R.values, np.median, n_resamples, seed)
    return {"median_R": float(np.median(R.values)), "ci_lo": lo, "ci_hi": hi, "n_repeats": len(R), "R": R}


def mean_coverage_with_ci(coverage: pd.Series, n_resamples: int = 2000, seed: int = 0) -> dict:
    vals = coverage.dropna().to_numpy(dtype=float)
    lo, hi = bootstrap_ci(vals, np.mean, n_resamples, seed)
    return {"mean_coverage": float(np.mean(vals)), "ci_lo": lo, "ci_hi": hi, "n": len(vals)}


def wilcoxon_description(R: pd.Series) -> dict:
    """Paired Wilcoxon signed-rank test on R_r, reported as description only
    -- never used for the decision (the plan's explicit instruction)."""
    try:
        stat, p = wilcoxon(R.to_numpy(dtype=float))
        return {"statistic": float(stat), "p_value": float(p)}
    except ValueError:
        return {"statistic": None, "p_value": None}


# ---------------------------------------------------------------------------
# H2 (validity)
# ---------------------------------------------------------------------------


H2_CELL_COLS = ["model", "n", "alpha"] + _VARIANT_KEY_COLS


def h2_outcome(
    df_all: pd.DataFrame, slack: float = H2_COVERAGE_SLACK, min_fraction: float = H2_MIN_FRACTION,
    n_resamples: int = 2000, seed: int = 0,
) -> dict:
    """Mean coverage >= 1 - alpha - slack, per dataset and per cell, where a
    cell is one (model, n, alpha, method, score, split_ratio, cv_k). A dataset
    fails H2 if any of its cells misses the threshold; each failing cell is
    reported with its mean, bootstrap CI and repeat count."""
    failing_cells: List[dict] = []
    for dataset, group in df_all.groupby("dataset"):
        for key, sub in group.groupby(H2_CELL_COLS, dropna=False):
            cov = sub["coverage"].dropna()
            if cov.empty:
                continue
            cell = dict(zip(H2_CELL_COLS, key))
            threshold = 1 - cell["alpha"] - slack
            if cov.mean() < threshold:
                res = mean_coverage_with_ci(cov, n_resamples=n_resamples, seed=seed)
                failing_cells.append({
                    "dataset": dataset, **cell, "threshold": threshold,
                    "mean_coverage": res["mean_coverage"], "ci_lo": res["ci_lo"],
                    "ci_hi": res["ci_hi"], "n_repeats": res["n"],
                })
    failing = sorted({c["dataset"] for c in failing_cells})
    n_datasets = df_all["dataset"].nunique()
    passed = n_datasets > 0 and (n_datasets - len(failing)) / n_datasets >= min_fraction
    return {
        "failing_datasets": failing, "failing_cells": failing_cells,
        "n_datasets": n_datasets, "passed": passed,
    }


# ---------------------------------------------------------------------------
# H1 (efficiency)
# ---------------------------------------------------------------------------


def h1_dataset_results(
    df_all: pd.DataFrame, model: str = PRIMARY_MODEL, alpha: float = PRIMARY_ALPHA,
    n_levels: tuple = H1_N_LEVELS, n_resamples: int = 2000, seed: int = 0,
) -> Dict[str, dict]:
    """Per dataset, the best (largest) median R over n in ``n_levels`` --
    the plan's "at n = 50 or n = 100" -- at the primary model and alpha."""
    out: Dict[str, dict] = {}
    for (dataset, task), group in df_all.groupby(["dataset", "task"]):
        best: Optional[dict] = None
        for n in n_levels:
            cell = group[(group["model"] == model) & (group["alpha"] == alpha) & (group["n"] == n)]
            if cell.empty:
                continue
            res = median_R_with_ci(cell, task, n_resamples=n_resamples, seed=seed)
            if best is None or res["median_R"] > best["median_R"]:
                best = {**res, "n": n}
        out[dataset] = {"task": task, **(best or {"median_R": None})}
    return out


def h1_outcome(
    dataset_results: Dict[str, dict], threshold: float = H1_THRESHOLD,
    borderline_lo: float = H1_BORDERLINE_LO, min_fraction: float = H1_MIN_FRACTION,
) -> dict:
    by_task: Dict[str, List[tuple]] = {}
    for dataset, res in dataset_results.items():
        by_task.setdefault(res["task"], []).append((dataset, res["median_R"]))

    task_pass: Dict[str, bool] = {}
    borderline: List[str] = []
    for task, items in by_task.items():
        n_pass = sum(1 for _, r in items if r is not None and r >= threshold)
        task_pass[task] = len(items) > 0 and n_pass / len(items) >= min_fraction
        for dataset, r in items:
            if r is not None and borderline_lo <= r < threshold:
                borderline.append(dataset)

    passing_tasks = sorted(t for t, ok in task_pass.items() if ok)
    return {"task_pass": task_pass, "passing_tasks": passing_tasks, "borderline_datasets": sorted(borderline)}


# ---------------------------------------------------------------------------
# H4 (framing only: why naive full CP is inefficient)
# ---------------------------------------------------------------------------

H4_WRONG_PROBA_THRESHOLD = 0.5
H4_EXCESS_RATIO_THRESHOLD = 2.0


def h4_summary(
    main_df: pd.DataFrame, full_cp_df: pd.DataFrame, h4_df: pd.DataFrame,
    model: str = PRIMARY_MODEL, n: int = 50, alpha: float = PRIMARY_ALPHA,
) -> dict:
    """Confirmed if the mean planted probability of a *wrong* label is
    >= 0.5 and full-CP excess set size is >= 2x that of ICJ+.

    Per dataset: the wrong-label probability is the mean over every
    (test point, wrong planted label, repeat); the excess ratio compares
    full CP with ICJ+ (both LAC) over the repeats the two share. Full CP is
    scored on its reduced test set and ICJ+ on the full one, so the ratio is
    descriptive of the two pipelines, not a paired difference. The overall
    figures average the per-dataset values, so each dataset counts once.
    ``planted_proba`` does not depend on alpha, so the h4 rows are read at one
    alpha only to avoid counting them three times.
    """
    h4 = h4_df[(h4_df["model"] == model) & (h4_df["n"] == n) & (h4_df["alpha"] == alpha) & ~h4_df["is_true_label"]]
    fcp = full_cp_df[
        (full_cp_df["model"] == model) & (full_cp_df["n"] == n)
        & (full_cp_df["alpha"] == alpha) & (full_cp_df["score"] == "lac")
    ]
    icj = main_df[
        (main_df["model"] == model) & (main_df["n"] == n) & (main_df["alpha"] == alpha)
        & (main_df["method"] == "jackknife_plus") & (main_df["score"] == "lac")
    ]

    rows = []
    for dataset in sorted(set(fcp["dataset"]) & set(icj["dataset"]) & set(h4["dataset"])):
        f = fcp[fcp["dataset"] == dataset].set_index("repeat")["mean_excess_size"].astype(float)
        i = icj[icj["dataset"] == dataset].set_index("repeat")["mean_excess_size"].astype(float)
        shared = sorted(set(f.index) & set(i.index))
        if not shared:
            continue
        f_mean, i_mean = float(f.loc[shared].mean()), float(i.loc[shared].mean())
        rows.append({
            "dataset": dataset,
            "mean_wrong_proba": float(h4[h4["dataset"] == dataset]["planted_proba"].mean()),
            "n_wrong_labels": int((h4["dataset"] == dataset).sum()),
            "full_cp_excess": f_mean, "icjp_excess": i_mean,
            "excess_ratio": f_mean / i_mean if i_mean > 0 else float("inf"),
            "n_shared_repeats": len(shared),
        })

    if not rows:
        return {"per_dataset": [], "mean_wrong_proba": None, "excess_ratio": None, "confirmed": None}
    wrong = float(np.mean([r["mean_wrong_proba"] for r in rows]))
    full_excess = float(np.mean([r["full_cp_excess"] for r in rows]))
    icjp_excess = float(np.mean([r["icjp_excess"] for r in rows]))
    ratio = full_excess / icjp_excess if icjp_excess > 0 else float("inf")
    return {
        "per_dataset": rows, "mean_wrong_proba": wrong,
        "full_cp_excess": full_excess, "icjp_excess": icjp_excess, "excess_ratio": ratio,
        "confirmed": bool(wrong >= H4_WRONG_PROBA_THRESHOLD and ratio >= H4_EXCESS_RATIO_THRESHOLD),
    }


# ---------------------------------------------------------------------------
# Mechanical decision rule: correctness -> H2 -> H1
# ---------------------------------------------------------------------------


def decide_outcome(
    df_all: pd.DataFrame, h3_summary: Optional[dict] = None,
    model: str = PRIMARY_MODEL, alpha: float = PRIMARY_ALPHA,
) -> dict:
    """Applies the pre-registered decision rule in its fixed order
    (correctness is assumed already checked by tests 1-5 before this runs
    on real results, per the handoff doc's rule 6): validity (H2) gates
    first, then efficiency (H1); H3 only decides the GO framing."""
    h2 = h2_outcome(df_all)
    if not h2["passed"]:
        return {
            "outcome": "STOP",
            "reason": f"H2 validity failed: coverage shortfall on {h2['failing_datasets']}",
            "scope": [], "borderline": [], "h2": h2, "h1": None,
        }

    dataset_results = h1_dataset_results(df_all, model=model, alpha=alpha)
    h1 = h1_outcome(dataset_results)
    if not h1["passing_tasks"]:
        return {
            "outcome": "PIVOT",
            "reason": "H1 efficiency threshold not met for any task type",
            "scope": [], "borderline": h1["borderline_datasets"], "h2": h2, "h1": h1,
        }

    symmetry_material = bool(h3_summary and h3_summary.get("material_asymmetry"))
    outcome = "GO-strong" if symmetry_material else "GO-efficiency"
    return {
        "outcome": outcome,
        "reason": f"H1 efficiency threshold met for {h1['passing_tasks']}",
        "scope": h1["passing_tasks"],
        "borderline": h1["borderline_datasets"],
        "h2": h2, "h1": h1,
    }
