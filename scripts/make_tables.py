"""Issue #8: Table A (median R with CI) and Table B (coverage) from the
pilot grid's result files. Run after the grid (issue #9) has produced
``results/runs/``; writes ``results/tables/table_a.csv``,
``table_b.csv`` and ``table_d_h4.csv`` (the H4 summary).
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


def _load_glob(root: Path, pattern: str, what: str) -> pd.DataFrame:
    paths = sorted(root.glob(f"*/*/*/{pattern}"))
    if not paths:
        raise FileNotFoundError(f"no {what} files under {root}")
    return pd.concat((pd.read_parquet(p) for p in paths), ignore_index=True)


def load_full_cp_results(root: Path) -> pd.DataFrame:
    return _load_glob(root, "full_cp_r*.parquet", "full-CP result")


def load_h4_results(root: Path) -> pd.DataFrame:
    return _load_glob(root, "h4_r*.parquet", "H4 planted-label")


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
    """Coverage per dataset and H2 cell (model, n, alpha, method, score, split
    ratio, K), flagging any cell below 1 - alpha - 0.02."""
    keys = ["dataset"] + analysis.H2_CELL_COLS
    rows = []
    for key, group in df_all.groupby(keys, dropna=False):
        cov = group["coverage"].dropna()
        if cov.empty:
            continue
        res = analysis.mean_coverage_with_ci(cov)
        cell = dict(zip(keys, key))
        threshold = 1 - cell["alpha"] - analysis.H2_COVERAGE_SLACK
        rows.append({
            **cell, "n_repeats": res["n"],
            "mean_coverage": res["mean_coverage"], "ci_lo": res["ci_lo"], "ci_hi": res["ci_hi"],
            "threshold": threshold, "below_threshold": res["mean_coverage"] < threshold,
        })
    return pd.DataFrame(rows).sort_values(keys).reset_index(drop=True)


def table_d(df_all: pd.DataFrame, full_cp: pd.DataFrame, h4: pd.DataFrame) -> pd.DataFrame:
    """H4 per classification dataset (TabPFN, n=50, alpha=0.10)."""
    summary = analysis.h4_summary(df_all, full_cp, h4)
    return pd.DataFrame(summary["per_dataset"])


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
    d = table_d(df_all, load_full_cp_results(Path(args.results_root)), load_h4_results(Path(args.results_root)))
    for name, table in (("table_a", a), ("table_b", b), ("table_d_h4", d)):
        table.to_csv(out_dir / f"{name}.csv", index=False)
        print(f"wrote {out_dir / f'{name}.csv'} ({len(table)} rows)")


if __name__ == "__main__":
    main()
