"""Issue #8: apply the pre-registered decision rule mechanically, in order
(correctness -> H2 -> H1), and print the outcome with the scope rule and
the borderline flag. Correctness (tests 1-5) is assumed already checked,
per the handoff doc's rule 6: real-data runs do not start until it passes.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tfmcp import analysis
from make_tables import load_full_cp_results, load_h4_results, load_main_results

OUTCOME_NEXT_STEP = {
    "GO-strong": "Run the full 10-week plan; the symmetry finding is the headline.",
    "GO-efficiency": "Run the full plan; lead with efficiency and a validated recipe.",
    "PIVOT": "Switch to the backup gap (weighted CP under covariate shift), reusing the code.",
    "STOP": "Fix the implementation before drawing any conclusion.",
}


def load_h3_summary(path: Path) -> dict | None:
    """Material per H3's threshold: flip rate >= 1% or largest change >= 0.01
    by default, and <= 1e-5 after the fixes."""
    if not path.exists():
        return None
    table_c = pd.read_csv(path)
    default_bad = (table_c["max_default_prob_change"] >= 0.01) | (table_c["max_lac_flip_rate_default"] >= 0.01)
    fixed_ok = (table_c["max_fixed_prob_change"] <= 1e-5) & (table_c["max_lac_flip_rate_fixed"] <= 1e-5)
    return {"material_asymmetry": bool((default_bad & fixed_ok).any())}


def print_h2_cells(h2: dict) -> None:
    n_fail = len(h2["failing_datasets"])
    print(f"H2: {h2['n_datasets'] - n_fail}/{h2['n_datasets']} datasets pass (need >= 7/8 or the same fraction)")
    for c in h2["failing_cells"]:
        variant = f"{c['method']}/{c['score']}"
        if pd.notna(c["split_ratio"]):
            variant += f"/split_ratio={c['split_ratio']}"
        if pd.notna(c["cv_k"]):
            variant += f"/K={int(c['cv_k'])}"
        print(
            f"  FAIL {c['dataset']} {c['model']} n={c['n']} alpha={c['alpha']} {variant}: "
            f"mean {c['mean_coverage']:.3f} (95% CI {c['ci_lo']:.3f}-{c['ci_hi']:.3f}, "
            f"{c['n_repeats']} repeats) < {c['threshold']:.3f}"
        )


def print_h1(df_all: pd.DataFrame) -> None:
    print("H1: median R at the better of n=50/100, TabPFN, alpha=0.10")
    for dataset, r in analysis.h1_dataset_results(df_all).items():
        if r["median_R"] is None:
            print(f"  {dataset} ({r['task']}): no data")
            continue
        print(
            f"  {dataset} ({r['task']}): R={r['median_R']:.3f} "
            f"(95% CI {r['ci_lo']:.3f}-{r['ci_hi']:.3f}) at n={r['n']}, {r['n_repeats']} repeats"
        )


def print_h4(summary: dict) -> None:
    if not summary["per_dataset"]:
        print("H4: no overlapping full-CP / ICJ+ / planted-label data")
        return
    print("H4 (TabPFN, n=50, alpha=0.10; framing only)")
    for r in summary["per_dataset"]:
        print(
            f"  {r['dataset']}: wrong-label proba {r['mean_wrong_proba']:.3f}, excess full CP "
            f"{r['full_cp_excess']:.2f} vs ICJ+ {r['icjp_excess']:.2f} "
            f"(x{r['excess_ratio']:.2f}, {r['n_shared_repeats']} shared repeats)"
        )
    print(
        f"  overall: wrong-label proba {summary['mean_wrong_proba']:.3f} (>= 0.5?), "
        f"excess ratio x{summary['excess_ratio']:.2f} (>= 2?) -> "
        f"{'confirmed' if summary['confirmed'] else 'not confirmed'}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root", default="results/runs")
    parser.add_argument("--table-c", default="results/tables/table_c_symmetry.csv")
    args = parser.parse_args()

    df_all = load_main_results(Path(args.results_root))
    h3_summary = load_h3_summary(Path(args.table_c))
    result = analysis.decide_outcome(df_all, h3_summary=h3_summary)

    print(f"Outcome: {result['outcome']}")
    print(f"Reason: {result['reason']}")
    print(f"Scope rule: {result['scope'] or 'none'}")
    print(f"Borderline datasets (0.05 <= median R < 0.10): {result['borderline'] or 'none'}")
    print(f"Next step: {OUTCOME_NEXT_STEP[result['outcome']]}")
    print()
    print_h2_cells(result["h2"])
    print_h1(df_all)
    root = Path(args.results_root)
    print_h4(analysis.h4_summary(df_all, load_full_cp_results(root), load_h4_results(root)))


if __name__ == "__main__":
    main()
