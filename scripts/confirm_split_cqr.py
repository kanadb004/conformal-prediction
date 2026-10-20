"""Follow-up to issue #6's test 3: confirm or refute a single borderline cell.

validate_tfm.py's first T4 run (20 repeats) found one narrow miss out of 19
coverage cells: regression split_cqr at the 80/20 ratio, mean 0.9346, 95% CI
[0.9107, 0.9585] excluding the 0.90 target (lower bound over by ~1.07 points).
The theoretical marginal mean at n_cal=20, alpha=0.10 is k/(n_cal+1) =
19/21 ~= 0.9048, so the observed mean is about 2.4 SE above that -- plausible
sampling noise at only 20 repeats, but worth a cheap, higher-power check
before deciding test 3 passed, rather than guessing.

fit_predict is already proven exactly deterministic (test 4: max_diff=0.0),
so repeats 0-19 here reproduce validate_tfm.py's original 20 bit-for-bit;
this just adds 60 more (seeds 20-79) for an 80-repeat combined estimate,
timing only the one metric (2 passes/repeat) instead of all of test 3's
methods.

Writes results/tables/confirm_split_cqr.json.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tfmcp import methods
from tfmcp.backends import get_algorithm
from tfmcp.data import make_synthetic_regression
from tfmcp.metrics import coverage_regression

ALPHA = 0.10
N_TRAIN = 100
N_TEST = 500
CAL_FRAC = 0.2
N_REPEATS = 80


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--repeats", type=int, default=N_REPEATS)
    parser.add_argument("--out", default="results/tables/confirm_split_cqr.json")
    args = parser.parse_args()

    coverages = []
    for seed in range(args.repeats):
        ctx_X, ctx_y, query_X, query_y = make_synthetic_regression(N_TRAIN, N_TEST, seed)
        cal_n = int(round(CAL_FRAC * N_TRAIN))
        cal_X, cal_y = ctx_X[:cal_n], ctx_y[:cal_n]
        train_X, train_y = ctx_X[cal_n:], ctx_y[cal_n:]
        algo = get_algorithm("tabpfn", "regression", device=args.device, model_version="v3.5", seed=0)
        res = methods.split_regression_cqr(algo, train_X, train_y, cal_X, cal_y, query_X, ALPHA)
        coverages.append(coverage_regression(query_y, res.lower, res.upper))

    arr = np.asarray(coverages)
    mean = float(arr.mean())
    se = float(arr.std(ddof=1) / math.sqrt(len(arr)))
    lo, hi = mean - 1.96 * se, mean + 1.96 * se
    target = 1 - ALPHA
    theoretical = math.ceil((1 - ALPHA) * (cal_n + 1)) / (cal_n + 1)

    result = {
        "n_repeats": args.repeats,
        "mean": mean,
        "ci_lo": lo,
        "ci_hi": hi,
        "target": target,
        "theoretical_marginal_mean": theoretical,
        "ci_contains_target": lo <= target <= hi,
        "per_repeat_coverage": coverages,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k != "per_repeat_coverage"}, indent=2))


if __name__ == "__main__":
    main()
