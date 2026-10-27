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
from make_tables import load_full_cp_results, load_h4_results, load_main_results, table_a

MODEL_COLORS = {"tabpfn": "#0072B2", "tabicl": "#E69F00"}
MODEL_ORDER = ["tabpfn", "tabicl"]
X_DODGE = {"tabpfn": -1.5, "tabicl": 1.5}  # keeps both models visible where they share an n


def figure_a(table_a_df: pd.DataFrame, out_dir: Path) -> list:
    """One figure per dataset: median R with its 95% bootstrap interval
    against n, one series per model, dashed at R = 0.10. Error bars rather
    than a line and band, so a model run at a single n (TabICL, n = 50 in the
    pilot-lite grid) still shows."""
    paths = []
    for dataset, group in table_a_df.groupby("dataset"):
        fig, ax = plt.subplots(figsize=(5, 3.5))
        for model in MODEL_ORDER:
            sub = group[group["model"] == model].sort_values("n")
            if sub.empty:
                continue
            yerr = [sub["median_R"] - sub["ci_lo"], sub["ci_hi"] - sub["median_R"]]
            ax.errorbar(
                sub["n"] + X_DODGE[model], sub["median_R"], yerr=yerr, marker="o", markersize=6, linewidth=2,
                capsize=3, color=MODEL_COLORS[model], label=model,
            )
        ax.axhline(analysis.H1_THRESHOLD, linestyle="--", color="#555555", linewidth=1, label="R = 0.10 (go threshold)")
        ax.set_xticks(sorted(group["n"].unique()))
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


def figure_b(df_all: pd.DataFrame, full_cp: pd.DataFrame, h4: pd.DataFrame, out_dir: Path) -> list:
    """Full CP versus ICJ+ excess set size (LAC, alpha = 0.10, the repeats
    both share) with the wrong-planted-label probability (H4), per
    classification dataset and model that has full-CP results."""
    paths = []
    alpha = analysis.PRIMARY_ALPHA
    for (dataset, model, n), fcp in full_cp[
        (full_cp["alpha"] == alpha) & (full_cp["score"] == "lac")
    ].groupby(["dataset", "model", "n"]):
        icjp = df_all[
            (df_all["dataset"] == dataset) & (df_all["model"] == model) & (df_all["n"] == n)
            & (df_all["alpha"] == alpha) & (df_all["method"] == "jackknife_plus")
            & (df_all["score"] == "lac")
        ]
        shared = sorted(set(fcp["repeat"]) & set(icjp["repeat"]))
        if not shared:
            continue
        cell_h4 = h4[
            (h4["dataset"] == dataset) & (h4["model"] == model) & (h4["n"] == n)
            & (h4["alpha"] == alpha) & ~h4["is_true_label"]
        ]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8, 3.5))
        bars = [
            fcp[fcp["repeat"].isin(shared)]["mean_excess_size"].mean(),
            icjp[icjp["repeat"].isin(shared)]["mean_excess_size"].astype(float).mean(),
        ]
        ax1.bar(["full CP", "ICJ+"], bars, color=[MODEL_COLORS[model], "#AAAAAA"])
        ax1.set_ylabel("Mean excess set size")
        ax1.set_title(f"Excess size ({len(shared)} shared repeats)")

        if not cell_h4.empty:
            ax2.hist(cell_h4["planted_proba"], bins=20, color=MODEL_COLORS[model])
            ax2.axvline(cell_h4["planted_proba"].mean(), linestyle="--", color="#555555",
                        label=f"mean = {cell_h4['planted_proba'].mean():.2f}")
            ax2.set_xlabel("P(planted label | x), wrong labels")
            ax2.set_ylabel("Count")
            ax2.legend(frameon=False, fontsize=8)
            ax2.set_title("H4: planted-label probability")

        fig.suptitle(f"Figure B: {dataset}, {model}, n={n}, alpha={alpha}")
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
    b_paths = figure_b(df_all, load_full_cp_results(root), load_h4_results(root), out_dir)
    for p in a_paths + b_paths:
        print(f"wrote {p}")


if __name__ == "__main__":
    main()
