"""Issue #6, tests 3-5 (Colab T4 only; import-guarded against tabpfn's absence).

- Test 3: TabPFN-3.5 on both synthetic sets, 20 repeats, all methods from the
  "synthetic TFM coverage check" budget line (split x3 ratios, ICJ+, CV+ K=5
  and K=10, cross-conformal CQR for regression) -- coverage within tolerance.
  Full CP is excluded here: it has its own budget line and is exercised by
  the pilot grid runner (#7), not this check.
- Test 4: two independent fit_predict calls on identical input agree to 1e-6.
- Test 5: shuffling context rows in the fixed pipeline changes no output by
  more than 1e-5.

N_TEST is cut from test 1's 5,000 to 500: GPU cost is dominated by the
number of forward passes (ICJ+'s n, CV+'s K), which batching the query rows
into one call does not multiply, so a smaller query batch only tightens
wall-clock per pass without changing the passes-per-repeat budget.

Writes results/tables/validation_tests_3_5.json. Exits non-zero if any test
fails (STOP-and-fix, per the handoff doc): do not proceed to #7 on failure.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tfmcp import methods
from tfmcp.algorithm import ClassMap
from tfmcp.backends import get_algorithm
from tfmcp.data import make_synthetic_classification, make_synthetic_regression
from tfmcp.metrics import coverage_classification, coverage_regression

ALPHA = 0.10
N_TRAIN = 100
N_TEST = 500
N_REPEATS = 20
CV_K_LIST = (5, 10)
RATIOS = (0.2, 0.3, 0.5)  # calibration fraction for 80/20, 70/30, 50/50


def _algo(backend: str, task: str, device: str, class_map=None, **kw):
    if backend != "tabpfn":
        kw.pop("model_version", None)
    return get_algorithm(backend, task, class_map=class_map, device=device, **kw)


def _split_regression_all_ratios(algo, ctx_X, ctx_y, query_X, alpha):
    out = {}
    n = len(ctx_y)
    for frac in RATIOS:
        cal_n = max(1, int(round(frac * n)))
        cal_X, cal_y = ctx_X[:cal_n], ctx_y[:cal_n]
        train_X, train_y = ctx_X[cal_n:], ctx_y[cal_n:]
        res = methods.split_regression_residual(algo, train_X, train_y, cal_X, cal_y, query_X, alpha)
        out[f"split_residual_{frac}"] = res
        cqr = methods.split_regression_cqr(algo, train_X, train_y, cal_X, cal_y, query_X, alpha)
        out[f"split_cqr_{frac}"] = cqr
    return out


def _split_classification_all_ratios(algo, ctx_X, ctx_y, query_X, alpha, class_map, rng):
    out = {}
    n = len(ctx_y)
    for frac in RATIOS:
        cal_n = max(1, int(round(frac * n)))
        cal_X, cal_y = ctx_X[:cal_n], ctx_y[:cal_n]
        train_X, train_y = ctx_X[cal_n:], ctx_y[cal_n:]
        lac = methods.split_classification_lac(
            algo, train_X, train_y, cal_X, cal_y, query_X, alpha, class_map
        )
        out[f"split_lac_{frac}"] = lac
        aps = methods.split_classification_aps(
            algo, train_X, train_y, cal_X, cal_y, query_X, alpha, class_map, rng
        )
        out[f"split_aps_{frac}"] = aps
    return out


def _run_regression_repeat(backend, device, seed):
    ctx_X, ctx_y, query_X, query_y = make_synthetic_regression(N_TRAIN, N_TEST, seed)
    algo = _algo(backend, "regression", device, model_version="v3.5" if backend == "tabpfn" else None, seed=0)
    cov = {}
    for name, res in _split_regression_all_ratios(algo, ctx_X, ctx_y, query_X, ALPHA).items():
        cov[name] = coverage_regression(query_y, res.lower, res.upper)
    jkp = methods.jackknife_plus_regression(algo, ctx_X, ctx_y, query_X, ALPHA)
    cov["jkp"] = coverage_regression(query_y, jkp.lower, jkp.upper)
    for K in CV_K_LIST:
        cvp = methods.cv_plus_regression(algo, ctx_X, ctx_y, query_X, ALPHA, K=K, seed=seed)
        cov[f"cvp_{K}"] = coverage_regression(query_y, cvp.lower, cvp.upper)
    xcqr = methods.cross_cqr_regression(algo, ctx_X, ctx_y, query_X, ALPHA, K=10, seed=seed)
    cov["cross_cqr_10"] = coverage_regression(query_y, xcqr.lower, xcqr.upper)
    return cov


def _run_classification_repeat(backend, device, seed, class_map):
    ctx_X, ctx_y, query_X, query_y = make_synthetic_classification(N_TRAIN, N_TEST, seed)
    y_idx = class_map.encode(query_y)
    algo = _algo(
        backend, "classification", device,
        model_version="v3.5" if backend == "tabpfn" else None,
        class_map=class_map, seed=0,
    )
    rng = np.random.default_rng(seed)
    cov = {}
    for name, res in _split_classification_all_ratios(algo, ctx_X, ctx_y, query_X, ALPHA, class_map, rng).items():
        cov[name] = coverage_classification(y_idx, res.keep)
    jkp = methods.jackknife_plus_classification(algo, ctx_X, ctx_y, query_X, ALPHA, class_map)
    cov["jkp"] = coverage_classification(y_idx, jkp.keep)
    for K in CV_K_LIST:
        cvp = methods.cv_plus_classification(algo, ctx_X, ctx_y, query_X, ALPHA, K=K, seed=seed, class_map=class_map)
        cov[f"cvp_{K}"] = coverage_classification(y_idx, cvp.keep)
    return cov


def _band(values):
    values = np.asarray(values, dtype=float)
    mean = float(values.mean())
    se = float(values.std(ddof=1) / math.sqrt(len(values))) if len(values) > 1 else 0.0
    return mean, mean - 1.96 * se, mean + 1.96 * se


def test_3_coverage(backend: str, device: str) -> dict:
    target = 1 - ALPHA
    reg_runs = [_run_regression_repeat(backend, device, r) for r in range(N_REPEATS)]
    class_map = ClassMap(np.arange(5))
    clf_runs = [_run_classification_repeat(backend, device, r, class_map) for r in range(N_REPEATS)]

    reg_keys = reg_runs[0].keys()
    clf_keys = clf_runs[0].keys()
    reg_summary = {k: _band([run[k] for run in reg_runs]) for k in reg_keys}
    clf_summary = {k: _band([run[k] for run in clf_runs]) for k in clf_keys}

    failures = []
    for k, (mean, lo, hi) in reg_summary.items():
        if k.startswith("split"):
            if not (lo <= target <= hi):
                failures.append(f"regression {k}: mean={mean:.4f} CI=[{lo:.4f},{hi:.4f}] excludes {target:.4f}")
        else:  # jkp / cvp / cross_cqr: one-sided >= 1 - 2*alpha
            if mean < target - 2 * ALPHA:
                failures.append(f"regression {k}: mean={mean:.4f} < {target - 2 * ALPHA:.4f}")
    for k, (mean, lo, hi) in clf_summary.items():
        if k.startswith("split"):
            if not (target - 0.015 <= mean <= target + 0.05):
                failures.append(f"classification {k}: mean={mean:.4f} outside [{target - 0.015:.4f},{target + 0.05:.4f}]")
        else:
            if mean < target - 2 * ALPHA:
                failures.append(f"classification {k}: mean={mean:.4f} < {target - 2 * ALPHA:.4f}")

    return {
        "passed": not failures,
        "failures": failures,
        "regression": {k: v[0] for k, v in reg_summary.items()},
        "classification": {k: v[0] for k, v in clf_summary.items()},
    }


def test_4_determinism(backend: str, device: str) -> dict:
    n_ctx, n_q = 50, 20
    rng = np.random.RandomState(0)
    ctx_X = rng.randn(n_ctx, 5)
    ctx_y_reg = np.sin(ctx_X[:, 0]) + ctx_X[:, 1] ** 2 + 0.1 * rng.randn(n_ctx)
    ctx_y_clf = rng.randint(0, 3, size=n_ctx)
    query_X = rng.randn(n_q, 5)

    reg_algo = _algo(backend, "regression", device, model_version="v3.5" if backend == "tabpfn" else None, seed=0)
    pred1 = reg_algo.fit_predict(ctx_X, ctx_y_reg, query_X)
    pred2 = reg_algo.fit_predict(ctx_X, ctx_y_reg, query_X)
    reg_diff = float(np.max(np.abs(pred1.median - pred2.median)))
    for lvl in pred1.quantiles:
        reg_diff = max(reg_diff, float(np.max(np.abs(pred1.quantiles[lvl] - pred2.quantiles[lvl]))))

    class_map = ClassMap(np.arange(3))
    clf_algo = _algo(
        backend, "classification", device,
        model_version="v3.5" if backend == "tabpfn" else None, class_map=class_map, seed=0,
    )
    p1 = clf_algo.fit_predict(ctx_X, ctx_y_clf, query_X)
    p2 = clf_algo.fit_predict(ctx_X, ctx_y_clf, query_X)
    clf_diff = float(np.max(np.abs(p1.proba - p2.proba)))

    max_diff = max(reg_diff, clf_diff)
    return {"passed": max_diff <= 1e-6, "max_diff": max_diff, "regression_diff": reg_diff, "classification_diff": clf_diff}


def test_5_symmetry(backend: str, device: str) -> dict:
    n_ctx, n_q = 50, 20
    rng = np.random.RandomState(1)
    ctx_X = rng.randn(n_ctx, 5)
    ctx_y_reg = np.sin(ctx_X[:, 0]) + ctx_X[:, 1] ** 2 + 0.1 * rng.randn(n_ctx)
    ctx_y_clf = rng.randint(0, 3, size=n_ctx)
    query_X = rng.randn(n_q, 5)
    perm = rng.permutation(n_ctx)

    reg_algo = _algo(backend, "regression", device, model_version="v3.5" if backend == "tabpfn" else None, seed=0)
    base = reg_algo.fit_predict(ctx_X, ctx_y_reg, query_X)
    shuf = reg_algo.fit_predict(ctx_X[perm], ctx_y_reg[perm], query_X)
    reg_diff = float(np.max(np.abs(base.median - shuf.median)))
    for lvl in base.quantiles:
        reg_diff = max(reg_diff, float(np.max(np.abs(base.quantiles[lvl] - shuf.quantiles[lvl]))))

    class_map = ClassMap(np.arange(3))
    clf_algo = _algo(
        backend, "classification", device,
        model_version="v3.5" if backend == "tabpfn" else None, class_map=class_map, seed=0,
    )
    base_c = clf_algo.fit_predict(ctx_X, ctx_y_clf, query_X)
    shuf_c = clf_algo.fit_predict(ctx_X[perm], ctx_y_clf[perm], query_X)
    clf_diff = float(np.max(np.abs(base_c.proba - shuf_c.proba)))

    max_diff = max(reg_diff, clf_diff)
    return {"passed": max_diff <= 1e-5, "max_diff": max_diff, "regression_diff": reg_diff, "classification_diff": clf_diff}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", default="tabpfn", choices=["tabpfn", "tabicl"])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", default="results/tables/validation_tests_3_5.json")
    args = parser.parse_args()

    t0 = time.time()
    results = {
        "backend": args.backend,
        "device": args.device,
        "test_3": test_3_coverage(args.backend, args.device),
        "test_4": test_4_determinism(args.backend, args.device),
        "test_5": test_5_symmetry(args.backend, args.device),
    }
    results["wall_seconds"] = time.time() - t0

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2))

    all_passed = all(results[f"test_{i}"]["passed"] for i in (3, 4, 5))
    print(json.dumps(results, indent=2))
    print(f"\nALL PASSED: {all_passed}" if all_passed else "\nSTOP AND FIX: at least one test failed")
    sys.exit(0 if all_passed else 1)


if __name__ == "__main__":
    main()
