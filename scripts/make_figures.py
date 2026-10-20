"""Issue #8: Figure A (R vs n per dataset) and Figure B (full CP vs ICJ+
excess size, with the H4 planted-label probability) from the pilot grid's
result files. Colors are the fixed, colorblind-safe Okabe-Ito categorical
pair (blue/orange), assigned by model identity in the same order everywhere,
per the dataviz skill's color-by-job and fixed-hue-order rules.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tfmcp import analysis
from make_tables import load_main_results, table_a

MODEL_COLORS = {"tabpfn": "#0072B2", "tabicl": "#E69F00"}
MODEL_ORDER = ["tabpfn", "tabicl"]


def figure_a(table_a_df: pd.DataFrame, out_dir: Path) -> list:
    """One figure per dataset: median R against n, one line per model,
    dashed at R = 0.10."""
    paths = []
    for dataset, group in table_a_df.groupby("dataset"):
        fig, ax = plt.subplots(figsize=(5, 3.5))
        for model in MODEL_ORDER:
            sub = group[group["model"] == model].sort_values("n")
            if sub.empty:
                continue
            ax.plot(sub["n"], sub["median_R"], marker="o", color=MODEL_COLORS[model], label=model)
            ax.fill_between(sub["n"], sub["ci_lo"], sub["ci_hi"], color=MODEL_COLORS[model], alpha=0.15)
        ax.axhline(analysis.H1_THRESHOLD, linestyle="--", color="#555555", linewidth=1, label="R = 0.10 (go threshold)")
        ax.set_xlabel("n (context size)")
        ax.set_ylabel("Median R")
        ax.set_title(f"Figure A: {dataset}")
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        path = out_dir / f"figure_a_{dataset}.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        paths.append(path)
    return paths


def _load_h4(root: Path, dataset: str, model: str, n: int) -> pd.DataFrame:
    path = root / dataset / model / f"n{n}"
    paths = sorted(path.glob("h4_r*.parquet"))
    if not paths:
        return pd.DataFrame()
    return pd.concat((pd.read_parquet(p) for p in paths), ignore_index=True)


def _load_full_cp(root: Path, dataset: str, model: str, n: int) -> pd.DataFrame:
    path = root / dataset / model / f"n{n}"
    paths = sorted(path.glob("full_cp_r*.parquet"))
    if not paths:
        return pd.DataFrame()
    return pd.concat((pd.read_parquet(p) for p in paths), ignore_index=True)


def figure_b(df_all: pd.DataFrame, root: Path, out_dir: Path) -> list:
    """Full CP versus ICJ+ excess set size, with the mean wrong-planted-label
    probability (H4), per classification dataset/model at n in {50, 100}."""
    paths = []
    clf = df_all[df_all["task"] == "classification"]
    cells = clf[["dataset", "model", "n"]].drop_duplicates()
    for _, row in cells.iterrows():
        dataset, model, n = row["dataset"], row["model"], int(row["n"])
        if n not in (50, 100):
            continue
        full_cp = _load_full_cp(root, dataset, model, n)
        h4 = _load_h4(root, dataset, model, n)
        icjp = clf[(clf["dataset"] == dataset) & (clf["model"] == model) & (clf["n"] == n)
                   & (clf["method"] == "jackknife_plus")]
        if full_cp.empty or icjp.empty:
            continue

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8, 3.5))
        bars = [full_cp["mean_excess_size"].mean(), icjp["mean_excess_size"].mean()]
        ax1.bar(["full CP", "ICJ+"], bars, color=[MODEL_COLORS[model], "#AAAAAA"])
        ax1.set_ylabel("Mean excess set size")
        ax1.set_title("Excess size")

        if not h4.empty:
            wrong = h4[~h4["is_true_label"]]
            ax2.hist(wrong["planted_proba"], bins=20, color=MODEL_COLORS[model])
            ax2.axvline(wrong["planted_proba"].mean(), linestyle="--", color="#555555",
                        label=f"mean = {wrong['planted_proba'].mean():.2f}")
            ax2.set_xlabel("P(planted label | x), wrong labels")
            ax2.set_ylabel("Count")
            ax2.legend(frameon=False, fontsize=8)
            ax2.set_title("H4: planted-label probability")

        fig.suptitle(f"Figure B: {dataset}, {model}, n={n}")
        fig.tight_layout()
        path = out_dir / f"figure_b_{dataset}_{model}_n{n}.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        paths.append(path)
    return paths


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root", default="results/runs")
    parser.add_argument("--out-dir", default="results/figures")
    args = parser.parse_args()

    root = Path(args.results_root)
    df_all = load_main_results(root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    a_paths = figure_a(table_a(df_all), out_dir)
    b_paths = figure_b(df_all, root, out_dir)
    for p in a_paths + b_paths:
        print(f"wrote {p}")


if __name__ == "__main__":
    main()
