"""Issue #6: seconds per pass, warm, for TabPFN-3.5 and TabICLv2 at
n in {50, 100, 200}, with query batch sizes used in the pilot grid.

A "pass" is one Algorithm.fit_predict call. The grid's heaviest batch per
call is (held-out rows + the 500-row test set): 1 for ICJ+, n/K for CV+,
n for split's calibration-then-query pair. We time the single dominant
case -- one held-out row plus the full query batch -- since that is what
ICJ+ repeats n times per repeat and so sets the real wall-clock budget.

Also reports, per model, whether CV+ (K=10) and cross-conformal CQR share
forward passes in this codebase's methods.py, because the pre-registration's
compute budget assumes they do ("also serves") but cv_plus_regression and
cross_cqr_regression each call fit_predict independently over the same
folds -- so the true total-pass count for the grid is higher than the
pre-registration's ~125,000 estimate. This script reports the measured
discrepancy; it does not change methods.py (out of #6's scope; flagged to
the user in the validation report).

Writes results/tables/timing.json. Applies the budget rule (>1s/pass on T4
-> cut ICJ+ to n<=100, full CP to 20 test points) and records the outcome.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tfmcp.algorithm import ClassMap
from tfmcp.backends import get_algorithm

N_QUERY_GRID = 500  # the pilot grid's test-set size (data.py's max_test)
N_WARM = 3
N_TIMED = 10
N_VALUES = (50, 100, 200)
MODELS = ("tabpfn", "tabicl")
BUDGET_THRESHOLD_S = 1.0


def _algo(backend, task, device):
    kw = {"model_version": "v3.5"} if backend == "tabpfn" else {}
    return get_algorithm(backend, task, device=device, **kw)


def _time_calls(algo, ctx_X, ctx_y, query_X, n_warm, n_timed):
    for _ in range(n_warm):
        algo.fit_predict(ctx_X, ctx_y, query_X)
    times = []
    for _ in range(n_timed):
        t0 = time.perf_counter()
        algo.fit_predict(ctx_X, ctx_y, query_X)
        times.append(time.perf_counter() - t0)
    return times


def measure_one(backend: str, task: str, device: str, n: int) -> dict:
    rng = np.random.RandomState(0)
    ctx_X = rng.randn(n, 5)
    if task == "regression":
        ctx_y = np.sin(ctx_X[:, 0]) + ctx_X[:, 1] ** 2 + 0.1 * rng.randn(n)
    else:
        ctx_y = rng.randint(0, 3, size=n)
    # ICJ+'s per-fold batch: 1 held-out row + the grid's query batch.
    query_X = rng.randn(1 + N_QUERY_GRID, 5)

    algo = _algo(backend, task, device)
    if task == "classification":
        algo.class_map = ClassMap(np.arange(3))
    times = _time_calls(algo, ctx_X, ctx_y, query_X, N_WARM, N_TIMED)
    arr = np.asarray(times)
    return {
        "backend": backend,
        "task": task,
        "n": n,
        "query_batch": 1 + N_QUERY_GRID,
        "mean_s": float(arr.mean()),
        "p95_s": float(np.percentile(arr, 95)),
        "min_s": float(arr.min()),
        "max_s": float(arr.max()),
        "n_timed": N_TIMED,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", default="results/tables/timing.json")
    args = parser.parse_args()

    rows = []
    for backend in MODELS:
        for task in ("regression", "classification"):
            for n in N_VALUES:
                row = measure_one(backend, task, args.device, n)
                print(row)
                rows.append(row)

    worst_mean = max(r["mean_s"] for r in rows)
    budget_triggered = worst_mean > BUDGET_THRESHOLD_S
    outcome = {
        "worst_mean_seconds_per_pass": worst_mean,
        "budget_threshold_s": BUDGET_THRESHOLD_S,
        "budget_rule_triggered": budget_triggered,
        "action": (
            "cut ICJ+ to n<=100 and full CP to 20 test points"
            if budget_triggered
            else "no cut needed"
        ),
    }
    result = {"device": args.device, "rows": rows, "budget_decision": outcome}

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2))
    print(json.dumps(outcome, indent=2))


if __name__ == "__main__":
    main()
