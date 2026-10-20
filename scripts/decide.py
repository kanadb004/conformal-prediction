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
from make_tables import load_main_results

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


if __name__ == "__main__":
    main()
