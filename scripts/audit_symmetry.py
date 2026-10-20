"""Issue #6 / H3: symmetry audit (Colab T4 only; import-guarded).

Models: TabPFN-3.5, TabICLv2, TabPFN v2 (symmetry-audit-only leg); each in
the default package pipeline (canonical=False, fixed=False) and the fixed
wrapper (canonical=True, fixed=True). TabPFN v2's row-signature switch does
not exist in the installed tabpfn==9.2.0 (issue #5/#6 discovery, recorded in
docs/environment.md); per the plan's own pre-agreed contingency, this script
reports the default-pipeline audit only for TabPFN v2 and does not attempt
to toggle a signature that is not there.

3 classification datasets at n=100 (vehicle, eucalyptus, analcatdata_dmft --
chosen as the first three classification tasks in configs/datasets.yaml;
LED-display is skipped here since it is the one dataset the plan already
flags as fold-risky at small n, which is irrelevant to this per-call audit
but keeps the choice consistent with the rest of the pilot). Ensemble size:
package default, and 1 estimator (both run, per the plan).

For each (model, pipeline, ensemble) setting: 20 random context row orders
on a fixed test set. Records the largest probability change and the LAC
set-membership flip rate against the order-0 baseline. Then, for the
primary model (TabPFN-3.5) only, compares ICJ+ coverage and width under the
default vs. the fixed pipeline (budget: this is the expensive, n-pass part
of the audit, so it is not repeated across all three models).

Output: results/tables/table_c_symmetry.csv
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tfmcp import methods
from tfmcp.algorithm import ClassMap
from tfmcp.backends import get_algorithm
from tfmcp.data import load_datasets_config, load_openml_dataset, split
from tfmcp.metrics import coverage_classification, mean_excess_size
from tfmcp.scores import lac_score, lac_set, split_quantile

N_CTX = 100
N_PERMUTATIONS = 20
ALPHA = 0.10
DATASET_NAMES = ("vehicle", "eucalyptus", "analcatdata_dmft")
PRIMARY_MODEL = "tabpfn"

# (backend, model_version-or-None, ensemble_size-or-None-for-default)
SETTINGS = [
    ("tabpfn", "v3.5", None),
    ("tabpfn", "v3.5", 1),
    ("tabicl", None, None),
    ("tabicl", None, 1),
    ("tabpfn", "v2", None),
    ("tabpfn", "v2", 1),
]


def _build_algo(backend, model_version, n_estimators, pipeline, class_map, device):
    kw = {"device": device, "canonical": pipeline == "fixed", "fixed": pipeline == "fixed"}
    if n_estimators is not None:
        kw["n_estimators"] = n_estimators
    if backend == "tabpfn":
        kw["model_version"] = model_version
    return get_algorithm(backend, "classification", class_map=class_map, **kw)


def _load_dataset(name: str):
    cfg = load_datasets_config()
    entry = next(d for d in cfg["datasets"] if d["name"] == name)
    X, y = load_openml_dataset(name, entry["openml_dataset_id"])
    return X, y


def audit_setting(backend, model_version, n_estimators, dataset_name, device):
    X, y = _load_dataset(dataset_name)
    parts = split(X, y, N_CTX, repeat_seed=0, task="classification")
    ctx_X, ctx_y = parts["train_X"], parts["train_y"]
    test_X = parts["test_X"][:50]
    class_map = ClassMap(y)
    rng = np.random.RandomState(0)

    results = []
    baseline_keep_fixed = None
    baseline_keep_default = None
    q = None
    for p in range(N_PERMUTATIONS):
        perm = np.arange(N_CTX) if p == 0 else rng.permutation(N_CTX)

        default_algo = _build_algo(backend, model_version, n_estimators, "default", class_map, device)
        pred_default = default_algo.fit_predict(ctx_X[perm], ctx_y[perm], test_X)

        fixed_algo = _build_algo(backend, model_version, n_estimators, "fixed", class_map, device)
        pred_fixed = fixed_algo.fit_predict(ctx_X[perm], ctx_y[perm], test_X)

        if p == 0:
            default_base = pred_default.proba
            fixed_base = pred_fixed.proba
            cal_n = 20
            cal_X, cal_y = ctx_X[:cal_n], ctx_y[:cal_n]
            cal_pred = fixed_algo.fit_predict(ctx_X[cal_n:], ctx_y[cal_n:], cal_X)
            y_idx_cal = class_map.encode(cal_y)
            q = split_quantile(lac_score(cal_pred.proba, y_idx_cal), ALPHA)
            baseline_keep_fixed = lac_set(fixed_base, q)

        default_diff = float(np.max(np.abs(pred_default.proba - default_base)))
        fixed_diff = float(np.max(np.abs(pred_fixed.proba - fixed_base)))
        # Same calibration quantile q for both pipelines (one fixed threshold
        # from the fixed-pipeline baseline, per p=0 above): the audit is of
        # how much each pipeline's own *output* moves against its own
        # permutation-0 baseline set, not of two independently-recalibrated
        # procedures.
        keep_now_default = lac_set(pred_default.proba, q)
        keep_now_fixed = lac_set(pred_fixed.proba, q)
        if p == 0:
            baseline_keep_default = keep_now_default
        flip_default = float(np.mean(keep_now_default != baseline_keep_default))
        flip_fixed = float(np.mean(keep_now_fixed != baseline_keep_fixed))
        results.append({
            "perm": p,
            "default_diff": default_diff,
            "fixed_diff": fixed_diff,
            "lac_flip_rate_default": flip_default,
            "lac_flip_rate_fixed": flip_fixed,
        })

    return {
        "dataset": dataset_name,
        "backend": backend,
        "model_version": model_version,
        "n_estimators": n_estimators or "default",
        "max_default_prob_change": max(r["default_diff"] for r in results),
        "max_fixed_prob_change": max(r["fixed_diff"] for r in results),
        "max_lac_flip_rate_default": max(r["lac_flip_rate_default"] for r in results),
        "max_lac_flip_rate_fixed": max(r["lac_flip_rate_fixed"] for r in results),
    }


def icj_plus_comparison(dataset_name, device):
    X, y = _load_dataset(dataset_name)
    parts = split(X, y, N_CTX, repeat_seed=0, task="classification")
    ctx_X, ctx_y = parts["train_X"], parts["train_y"]
    test_X, test_y = parts["test_X"][:50], parts["test_y"][:50]
    class_map = ClassMap(y)
    y_idx = class_map.encode(test_y)

    out = {}
    for pipeline in ("default", "fixed"):
        algo = _build_algo(PRIMARY_MODEL, "v3.5", None, pipeline, class_map, device)
        res = methods.jackknife_plus_classification(algo, ctx_X, ctx_y, test_X, ALPHA, class_map)
        out[f"icjp_coverage_{pipeline}"] = coverage_classification(y_idx, res.keep)
        out[f"icjp_excess_size_{pipeline}"] = mean_excess_size(res.keep)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", default="results/tables/table_c_symmetry.csv")
    args = parser.parse_args()

    rows = []
    t0 = time.time()
    for backend, model_version, n_estimators in SETTINGS:
        for dataset_name in DATASET_NAMES:
            print(f"auditing {backend} {model_version} n_est={n_estimators} on {dataset_name}...")
            try:
                row = audit_setting(backend, model_version, n_estimators, dataset_name, args.device)
            except Exception as exc:  # noqa: BLE001 -- record and continue; e.g. a v2 license gap
                row = {
                    "dataset": dataset_name,
                    "backend": backend,
                    "model_version": model_version,
                    "n_estimators": n_estimators or "default",
                    "error": str(exc),
                }
            rows.append(row)

    icj_rows = []
    for dataset_name in DATASET_NAMES:
        print(f"ICJ+ default-vs-fixed comparison on {dataset_name}...")
        icj_row = {"dataset": dataset_name, "backend": PRIMARY_MODEL}
        icj_row.update(icj_plus_comparison(dataset_name, args.device))
        icj_rows.append(icj_row)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({k for r in rows for k in r})
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    icj_path = out_path.with_name("table_c_icjp_default_vs_fixed.csv")
    icj_fieldnames = sorted({k for r in icj_rows for k in r})
    with open(icj_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=icj_fieldnames)
        writer.writeheader()
        writer.writerows(icj_rows)

    print(f"wrote {out_path} ({len(rows)} rows) and {icj_path} ({len(icj_rows)} rows) in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
