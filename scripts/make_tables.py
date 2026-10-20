"""Issue #8: Table A (median R with CI) and Table B (coverage) from the
pilot grid's result files. Run after the grid (issue #9) has produced
``results/runs/``; writes ``results/tables/table_a.csv`` and
``results/tables/table_b.csv``.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tfmcp import analysis


def load_main_results(root: Path) -> pd.DataFrame:
    """Every ``r*.parquet`` under ``results/runs/`` (main-pool rows; excludes
    the separate ``full_cp_r*.parquet`` and ``h4_r*.parquet`` files)."""
    paths = sorted(p for p in root.glob("*/*/*/r*.parquet") if not p.name.startswith(("full_cp_", "h4_")))
    if not paths:
        raise FileNotFoundError(f"no main-pool result files under {root}")
    return pd.concat((pd.read_parquet(p) for p in paths), ignore_index=True)


def table_a(df_all: pd.DataFrame, alpha: float = analysis.PRIMARY_ALPHA) -> pd.DataFrame:
    """Median R with 95% interval per dataset, n and model, at alpha=0.10."""
    rows = []
    for (dataset, task, model, n), group in df_all.groupby(["dataset", "task", "model", "n"]):
        cell = group[group["alpha"] == alpha]
        if cell.empty:
            continue
        try:
            res = analysis.median_R_with_ci(cell, task)
        except ValueError:
            continue
        wilcoxon = analysis.wilcoxon_description(res["R"])
        rows.append({
            "dataset": dataset, "task": task, "model": model, "n": n, "alpha": alpha,
            "median_R": res["median_R"], "ci_lo": res["ci_lo"], "ci_hi": res["ci_hi"],
            "n_repeats": res["n_repeats"],
            "wilcoxon_p_description_only": wilcoxon["p_value"],
        })
    return pd.DataFrame(rows).sort_values(["task", "dataset", "model", "n"]).reset_index(drop=True)


def table_b(df_all: pd.DataFrame) -> pd.DataFrame:
    """Coverage per dataset, n, model, alpha and method, flagging any cell
    below 1 - alpha - 0.02."""
    rows = []
    for (dataset, n, model, alpha, method), group in df_all.groupby(
        ["dataset", "n", "model", "alpha", "method"]
    ):
        cov = group["coverage"].dropna()
        if cov.empty:
            continue
        res = analysis.mean_coverage_with_ci(cov)
        threshold = 1 - alpha - analysis.H2_COVERAGE_SLACK
        rows.append({
            "dataset": dataset, "n": n, "model": model, "alpha": alpha, "method": method,
            "mean_coverage": res["mean_coverage"], "ci_lo": res["ci_lo"], "ci_hi": res["ci_hi"],
            "threshold": threshold, "below_threshold": res["mean_coverage"] < threshold,
        })
    return pd.DataFrame(rows).sort_values(["dataset", "n", "model", "alpha", "method"]).reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root", default="results/runs")
    parser.add_argument("--out-dir", default="results/tables")
    args = parser.parse_args()

    df_all = load_main_results(Path(args.results_root))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    a = table_a(df_all)
    b = table_b(df_all)
    a.to_csv(out_dir / "table_a.csv", index=False)
    b.to_csv(out_dir / "table_b.csv", index=False)
    print(f"wrote {out_dir / 'table_a.csv'} ({len(a)} rows)")
    print(f"wrote {out_dir / 'table_b.csv'} ({len(b)} rows)")


if __name__ == "__main__":
    main()
