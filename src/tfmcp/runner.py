"""Issue #7: pilot grid expansion, chunking and the resumable per-repeat runner.

A *cell* is one (dataset, model, n) combination of the main pool (split CP,
CV+, cross-conformal CQR, and ICJ+ where the budget rule allows it), or one
(dataset, model, n) combination of the separate full-CP pool (classification
only, n in ``full_cp.n_levels``). A *chunk* is a cell split further by
repeat range so it stays under ``chunk_minutes_budget`` of T4 time, using
the seconds-per-pass measured in #6 (``results/tables/timing.json``).

Every method call goes through ``methods.py`` exactly as issue #2 wrote it;
nothing here re-implements a method or shares forward passes across alpha
levels or across methods that the plan assumed would share them (see the
note in ``configs/pilot.yaml``) -- chunk-time estimates use the real pass
count instead.
"""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
import time
from dataclasses import dataclass
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import yaml

from . import methods
from .algorithm import ClassMap
from .backends import get_algorithm
from .data import split as split_dataset

RESULTS_ROOT = Path("results/runs")

# Backends that take device / model_version; the sklearn backends (used by
# tests and by any CPU smoke chunk run with "ridge"/"logistic") do not.
_TFM_BACKENDS = {"tabpfn", "tabicl"}


# ---------------------------------------------------------------------------
# Config loading
# ---------------------------------------------------------------------------


def load_pilot_config(path: str = "configs/pilot.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def load_timing_table(path: str = "results/tables/timing.json") -> Dict[tuple, float]:
    """(backend, task, n) -> measured mean seconds per forward pass."""
    p = Path(path)
    if not p.exists():
        return {}
    with open(p) as f:
        data = json.load(f)
    table = {}
    for row in data.get("rows", []):
        table[(row["backend"], row["task"], row["n"])] = row["mean_s"]
    return table


# ---------------------------------------------------------------------------
# Chunk identity
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ChunkSpec:
    dataset: str
    model: str
    task: str  # "regression" | "classification"
    n: int
    kind: str  # "main" | "full_cp"
    repeat_start: int
    repeat_end: int  # exclusive

    @property
    def id(self) -> str:
        return f"{self.dataset}|{self.model}|n{self.n}|{self.kind}|r{self.repeat_start}-{self.repeat_end}"

    @property
    def repeats(self) -> range:
        return range(self.repeat_start, self.repeat_end)


def parse_chunk_id(chunk_id: str, task_lookup: Dict[str, str]) -> ChunkSpec:
    dataset, model, n_part, kind, r_part = chunk_id.split("|")
    n = int(n_part[1:])
    r_start, r_end = (int(x) for x in r_part[1:].split("-"))
    task = task_lookup[dataset]
    return ChunkSpec(
        dataset=dataset, model=model, task=task, n=n, kind=kind,
        repeat_start=r_start, repeat_end=r_end,
    )


# ---------------------------------------------------------------------------
# Pass-count estimates (for chunk-time planning only; see module docstring)
# ---------------------------------------------------------------------------


def count_passes_main(task: str, n: int, cfg: dict, include_jackknife: bool) -> int:
    n_ratios = len(cfg["split_ratios"])
    n_alphas = len(cfg["alpha_levels"])
    cv_k_levels = cfg["cv_k_levels"]
    if cfg.get("forward_pass_cache"):
        # Unique forward passes per repeat: split residual/CQR (and LAC/APS)
        # share their two calls per ratio, CV+ at K also serves cross-conformal
        # CQR at the same K, and alpha levels reuse every call.
        ks = set(cv_k_levels)
        if task == "regression":
            ks.add(cfg["cross_cqr_k"])
        return n_ratios * 2 + sum(ks) + (n if include_jackknife else 0)
    if task == "regression":
        per_alpha = n_ratios * 2  # residual
        per_alpha += n_ratios * 2  # cqr
        per_alpha += sum(cv_k_levels)  # cv+ at each K
        per_alpha += cfg["cross_cqr_k"]  # cross-conformal cqr
    else:
        per_alpha = n_ratios * 2  # lac
        per_alpha += n_ratios * 2  # aps
        per_alpha += sum(cv_k_levels)  # cv+ at each K
    if include_jackknife:
        per_alpha += n
    return per_alpha * n_alphas


def count_passes_full_cp(n_classes: int, m_test_points: int, n_alphas: int, forward_pass_cache: bool = False) -> int:
    if forward_pass_cache:
        return m_test_points * n_classes  # the augmented calls are the same for every alpha
    return m_test_points * n_classes * n_alphas


def _mean_seconds_per_pass(timing_table: Dict[tuple, float], model: str, task: str, n: int) -> float:
    if (model, task, n) in timing_table:
        return timing_table[(model, task, n)]
    if timing_table:
        # Fall back to the worst measured pass time for this model/task, so
        # an unmeasured n is estimated conservatively rather than at 0.
        candidates = [v for (m, t, _), v in timing_table.items() if m == model and t == task]
        if candidates:
            return max(candidates)
    return 1.0  # no timing table yet: assume the budget-rule threshold


def estimate_cell_seconds_per_repeat(
    dataset: str, model: str, task: str, n: int, kind: str, cfg: dict,
    datasets_cfg: dict, timing_table: Dict[tuple, float],
) -> float:
    sec_per_pass = _mean_seconds_per_pass(timing_table, model, task, n)
    n_alphas = len(cfg["alpha_levels"])
    if kind == "full_cp":
        n_classes = _n_classes(datasets_cfg, dataset)
        passes = count_passes_full_cp(
            n_classes, cfg["full_cp"]["m_test_points"], n_alphas, bool(cfg.get("forward_pass_cache")),
        )
    else:
        include_jk = n <= cfg["icj_plus_max_n"]
        passes = count_passes_main(task, n, cfg, include_jk)
    return passes * sec_per_pass


def _n_classes(datasets_cfg: dict, dataset: str) -> int:
    for d in datasets_cfg["datasets"]:
        if d["name"] == dataset:
            return d["expected_classes"]
    raise KeyError(dataset)


def task_lookup(datasets_cfg: dict) -> Dict[str, str]:
    return {d["name"]: d["task"] for d in datasets_cfg["datasets"]}


# ---------------------------------------------------------------------------
# Grid expansion and chunking
# ---------------------------------------------------------------------------


def expand_main_cells(cfg: dict, datasets_cfg: dict) -> List[tuple]:
    """(dataset, model, task, n) for every main-pool cell in the grid."""
    cells = []
    for d in datasets_cfg["datasets"]:
        for model in cfg["models"]:
            for n in cfg["n_levels"]:
                cells.append((d["name"], model, d["task"], n))
    return cells


def expand_full_cp_cells(cfg: dict, datasets_cfg: dict) -> List[tuple]:
    """(dataset, model, task, n) for every full-CP cell (classification only)."""
    cells = []
    for d in datasets_cfg["datasets"]:
        if d["task"] != "classification":
            continue
        for model in cfg["models"]:
            for n in cfg["full_cp"]["n_levels"]:
                cells.append((d["name"], model, d["task"], n))
    return cells


def _repeats_for(kind: str, n: int, cfg: dict) -> int:
    if kind == "full_cp":
        return cfg["full_cp"]["repeats"]
    return cfg["repeats_by_n"][n]


def chunk_cell(
    dataset: str, model: str, task: str, n: int, kind: str, cfg: dict,
    datasets_cfg: dict, timing_table: Dict[tuple, float],
) -> List[ChunkSpec]:
    n_repeats = _repeats_for(kind, n, cfg)
    seconds_per_repeat = estimate_cell_seconds_per_repeat(
        dataset, model, task, n, kind, cfg, datasets_cfg, timing_table
    )
    budget_seconds = cfg["chunk_minutes_budget"] * 60
    repeats_per_chunk = max(1, int(budget_seconds // max(seconds_per_repeat, 1e-9)))
    chunks = []
    start = 0
    while start < n_repeats:
        end = min(start + repeats_per_chunk, n_repeats)
        chunks.append(ChunkSpec(dataset, model, task, n, kind, start, end))
        start = end
    return chunks


def list_chunks(
    cfg: dict, datasets_cfg: dict, timing_table: Dict[tuple, float],
) -> List[tuple]:
    """[(ChunkSpec, estimated_minutes), ...] for the whole grid."""
    out = []
    for dataset, model, task, n in expand_main_cells(cfg, datasets_cfg):
        seconds_per_repeat = estimate_cell_seconds_per_repeat(
            dataset, model, task, n, "main", cfg, datasets_cfg, timing_table
        )
        for spec in chunk_cell(dataset, model, task, n, "main", cfg, datasets_cfg, timing_table):
            minutes = seconds_per_repeat * len(spec.repeats) / 60.0
            out.append((spec, minutes))
    for dataset, model, task, n in expand_full_cp_cells(cfg, datasets_cfg):
        seconds_per_repeat = estimate_cell_seconds_per_repeat(
            dataset, model, task, n, "full_cp", cfg, datasets_cfg, timing_table
        )
        for spec in chunk_cell(dataset, model, task, n, "full_cp", cfg, datasets_cfg, timing_table):
            minutes = seconds_per_repeat * len(spec.repeats) / 60.0
            out.append((spec, minutes))
    return out


def list_run_order(
    cfg: dict, datasets_cfg: dict, timing_table: Dict[tuple, float],
) -> List[tuple]:
    """[(ChunkSpec, estimated_minutes), ...] for ``cfg["run_order"]``, in that order."""
    tasks = task_lookup(datasets_cfg)
    out = []
    seen = set()
    for chunk_id in cfg["run_order"]:
        if chunk_id in seen:
            raise ValueError(f"duplicate chunk in run_order: {chunk_id}")
        seen.add(chunk_id)
        spec = parse_chunk_id(chunk_id, tasks)
        seconds_per_repeat = estimate_cell_seconds_per_repeat(
            spec.dataset, spec.model, spec.task, spec.n, spec.kind, cfg, datasets_cfg, timing_table
        )
        out.append((spec, seconds_per_repeat * len(spec.repeats) / 60.0))
    return out


# ---------------------------------------------------------------------------
# Run metadata
# ---------------------------------------------------------------------------


def _git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL
        ).decode().strip()
    except Exception:
        return "unknown"


def _package_versions() -> str:
    names = ["numpy", "pandas", "scikit-learn", "scipy", "mapie", "openml", "tabpfn", "tabicl", "torch"]
    versions = {}
    for name in names:
        try:
            versions[name] = importlib_metadata.version(name)
        except importlib_metadata.PackageNotFoundError:
            continue
    return json.dumps(versions, sort_keys=True)


def run_meta(device: str) -> dict:
    return {
        "commit_sha": _git_sha(),
        "package_versions": _package_versions(),
        "device": device,
    }


# ---------------------------------------------------------------------------
# Result paths and atomic writes
# ---------------------------------------------------------------------------


def result_path(dataset: str, model: str, n: int, repeat: int, root: Path = RESULTS_ROOT) -> Path:
    return root / dataset / model / f"n{n}" / f"r{repeat}.parquet"


def full_cp_path(dataset: str, model: str, n: int, repeat: int, root: Path = RESULTS_ROOT) -> Path:
    return root / dataset / model / f"n{n}" / f"full_cp_r{repeat}.parquet"


def h4_path(dataset: str, model: str, n: int, repeat: int, root: Path = RESULTS_ROOT) -> Path:
    return root / dataset / model / f"n{n}" / f"h4_r{repeat}.parquet"


def _loadable(path: Path) -> bool:
    if not path.exists():
        return False
    try:
        pd.read_parquet(path)
        return True
    except Exception:
        return False


def atomic_write_parquet(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        df.to_parquet(tmp_path)
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


# ---------------------------------------------------------------------------
# One-repeat computation
# ---------------------------------------------------------------------------


def _base_row(meta: dict, dataset: str, model: str, task: str, n: int, repeat: int, alpha: float) -> dict:
    return {
        "dataset": dataset, "model": model, "task": task, "n": n,
        "repeat": repeat, "alpha": alpha,
        "commit_sha": meta["commit_sha"], "package_versions": meta["package_versions"],
        "device": meta["device"],
    }


def _passes_executed(algo, misses_before: int, rows: List[dict]) -> int:
    """Forward passes actually run for one repeat: the cache misses when the
    memo is on, otherwise every logical pass."""
    if getattr(algo, "cache", False):
        return algo.cache_misses - misses_before
    return sum(r["n_passes"] for r in rows)


def _timed(fn, *args, **kw):
    t0 = time.perf_counter()
    out = fn(*args, **kw)
    return out, time.perf_counter() - t0


def run_main_repeat(
    algo, task: str, ctx_X: np.ndarray, ctx_y: np.ndarray, query_X: np.ndarray, query_y: np.ndarray,
    cfg: dict, n: int, repeat: int, meta: dict, dataset: str, model: str,
    class_map: Optional[ClassMap] = None, rng: Optional[np.random.Generator] = None,
) -> pd.DataFrame:
    from .metrics import (
        coverage_classification, coverage_regression, empty_rate, infinite_rate_regression,
        interval_score, mean_excess_size, mean_width, singleton_rate,
    )

    include_jk = n <= cfg["icj_plus_max_n"]
    rows: List[dict] = []
    misses_before = getattr(algo, "cache_misses", 0)
    n_ctx = len(ctx_y)
    y_idx_query = class_map.encode(query_y) if class_map is not None else None
    largest_class = int(np.unique(ctx_y, return_counts=True)[1].max()) if task == "classification" else 0

    for alpha in cfg["alpha_levels"]:
        base = _base_row(meta, dataset, model, task, n, repeat, alpha)

        if task == "regression":
            for ratio in cfg["split_ratios"]:
                cal_n = max(1, int(round(ratio * n_ctx)))
                cal_X, cal_y = ctx_X[:cal_n], ctx_y[:cal_n]
                train_X, train_y = ctx_X[cal_n:], ctx_y[cal_n:]

                res, wall = _timed(methods.split_regression_residual, algo, train_X, train_y, cal_X, cal_y, query_X, alpha)
                rows.append({**base, "method": "split", "score": "residual", "split_ratio": ratio, "cv_k": None,
                             "coverage": coverage_regression(query_y, res.lower, res.upper),
                             "mean_width": mean_width(res.lower, res.upper),
                             "infinite_rate": infinite_rate_regression(res.lower, res.upper),
                             "interval_score": interval_score(query_y, res.lower, res.upper, alpha),
                             "mean_excess_size": None, "singleton_rate": None, "empty_rate": None,
                             "missing_class_calls": res.missing_class_calls, "n_passes": res.n_passes, "wall_seconds": wall})

                res, wall = _timed(methods.split_regression_cqr, algo, train_X, train_y, cal_X, cal_y, query_X, alpha)
                rows.append({**base, "method": "split", "score": "cqr", "split_ratio": ratio, "cv_k": None,
                             "coverage": coverage_regression(query_y, res.lower, res.upper),
                             "mean_width": mean_width(res.lower, res.upper),
                             "infinite_rate": infinite_rate_regression(res.lower, res.upper),
                             "interval_score": interval_score(query_y, res.lower, res.upper, alpha),
                             "mean_excess_size": None, "singleton_rate": None, "empty_rate": None,
                             "missing_class_calls": res.missing_class_calls, "n_passes": res.n_passes, "wall_seconds": wall})

            for K in cfg["cv_k_levels"]:
                res, wall = _timed(methods.cv_plus_regression, algo, ctx_X, ctx_y, query_X, alpha, K=K, seed=repeat)
                rows.append({**base, "method": "cv_plus", "score": "residual", "split_ratio": None, "cv_k": K,
                             "coverage": coverage_regression(query_y, res.lower, res.upper),
                             "mean_width": mean_width(res.lower, res.upper),
                             "infinite_rate": infinite_rate_regression(res.lower, res.upper),
                             "interval_score": interval_score(query_y, res.lower, res.upper, alpha),
                             "mean_excess_size": None, "singleton_rate": None, "empty_rate": None,
                             "missing_class_calls": res.missing_class_calls, "n_passes": res.n_passes, "wall_seconds": wall})

            K = cfg["cross_cqr_k"]
            res, wall = _timed(methods.cross_cqr_regression, algo, ctx_X, ctx_y, query_X, alpha, K=K, seed=repeat)
            rows.append({**base, "method": "cross_cqr", "score": "cqr", "split_ratio": None, "cv_k": K,
                         "coverage": coverage_regression(query_y, res.lower, res.upper),
                         "mean_width": mean_width(res.lower, res.upper),
                         "infinite_rate": infinite_rate_regression(res.lower, res.upper),
                         "interval_score": interval_score(query_y, res.lower, res.upper, alpha),
                         "mean_excess_size": None, "singleton_rate": None, "empty_rate": None,
                         "missing_class_calls": res.missing_class_calls, "n_passes": res.n_passes, "wall_seconds": wall})

            if include_jk:
                res, wall = _timed(methods.jackknife_plus_regression, algo, ctx_X, ctx_y, query_X, alpha)
                rows.append({**base, "method": "jackknife_plus", "score": "residual", "split_ratio": None, "cv_k": None,
                             "coverage": coverage_regression(query_y, res.lower, res.upper),
                             "mean_width": mean_width(res.lower, res.upper),
                             "infinite_rate": infinite_rate_regression(res.lower, res.upper),
                             "interval_score": interval_score(query_y, res.lower, res.upper, alpha),
                             "mean_excess_size": None, "singleton_rate": None, "empty_rate": None,
                             "missing_class_calls": res.missing_class_calls, "n_passes": res.n_passes, "wall_seconds": wall})

        else:  # classification
            for ratio in cfg["split_ratios"]:
                cal_n = max(1, int(round(ratio * n_ctx)))
                cal_X, cal_y = ctx_X[:cal_n], ctx_y[:cal_n]
                train_X, train_y = ctx_X[cal_n:], ctx_y[cal_n:]

                res, wall = _timed(methods.split_classification_lac, algo, train_X, train_y, cal_X, cal_y, query_X, alpha, class_map)
                rows.append({**base, "method": "split", "score": "lac", "split_ratio": ratio, "cv_k": None,
                             "coverage": coverage_classification(y_idx_query, res.keep),
                             "mean_width": None, "infinite_rate": None, "interval_score": None,
                             "mean_excess_size": mean_excess_size(res.keep), "singleton_rate": singleton_rate(res.keep),
                             "empty_rate": empty_rate(res.keep),
                             "missing_class_calls": res.missing_class_calls, "n_passes": res.n_passes, "wall_seconds": wall})

                res, wall = _timed(methods.split_classification_aps, algo, train_X, train_y, cal_X, cal_y, query_X, alpha, class_map, rng)
                rows.append({**base, "method": "split", "score": "aps", "split_ratio": ratio, "cv_k": None,
                             "coverage": coverage_classification(y_idx_query, res.keep),
                             "mean_width": None, "infinite_rate": None, "interval_score": None,
                             "mean_excess_size": mean_excess_size(res.keep), "singleton_rate": singleton_rate(res.keep),
                             "empty_rate": empty_rate(res.keep),
                             "missing_class_calls": res.missing_class_calls, "n_passes": res.n_passes, "wall_seconds": wall})

            for K in cfg["cv_k_levels"]:
                if K > largest_class:
                    # Stratified folds are impossible when no class has K rows
                    # (LED at n=50). Pre-registered mitigation: run the smaller K only.
                    continue
                res, wall = _timed(methods.cv_plus_classification, algo, ctx_X, ctx_y, query_X, alpha, K=K, seed=repeat, class_map=class_map)
                rows.append({**base, "method": "cv_plus", "score": "lac", "split_ratio": None, "cv_k": K,
                             "coverage": coverage_classification(y_idx_query, res.keep),
                             "mean_width": None, "infinite_rate": None, "interval_score": None,
                             "mean_excess_size": mean_excess_size(res.keep), "singleton_rate": singleton_rate(res.keep),
                             "empty_rate": empty_rate(res.keep),
                             "missing_class_calls": res.missing_class_calls, "n_passes": res.n_passes,
                             "wall_seconds": wall, "fold_missing_class": len(res.fold_missing_class)})

            if include_jk:
                res, wall = _timed(methods.jackknife_plus_classification, algo, ctx_X, ctx_y, query_X, alpha, class_map)
                rows.append({**base, "method": "jackknife_plus", "score": "lac", "split_ratio": None, "cv_k": None,
                             "coverage": coverage_classification(y_idx_query, res.keep),
                             "mean_width": None, "infinite_rate": None, "interval_score": None,
                             "mean_excess_size": mean_excess_size(res.keep), "singleton_rate": singleton_rate(res.keep),
                             "empty_rate": empty_rate(res.keep),
                             "missing_class_calls": res.missing_class_calls, "n_passes": res.n_passes,
                             "wall_seconds": wall, "fold_missing_class": len(res.fold_missing_class)})

    df = pd.DataFrame(rows)
    # n_passes stays the logical count; with the cache on, wall_seconds of a
    # method covers only its cache misses.
    df["passes_executed"] = _passes_executed(algo, misses_before, rows)
    return df


def run_full_cp_repeat(
    algo, ctx_X: np.ndarray, ctx_y: np.ndarray, query_X: np.ndarray, query_y: np.ndarray,
    class_map: ClassMap, cfg: dict, n: int, repeat: int, meta: dict, dataset: str, model: str,
):
    from .metrics import coverage_classification, empty_rate, mean_excess_size, singleton_rate

    rows: List[dict] = []
    h4_rows: List[dict] = []
    misses_before = getattr(algo, "cache_misses", 0)
    y_idx_query = class_map.encode(query_y)

    for alpha in cfg["alpha_levels"]:
        base = _base_row(meta, dataset, model, "classification", n, repeat, alpha)
        (res, planted_proba), wall = _timed(methods.full_cp_classification, algo, ctx_X, ctx_y, query_X, alpha, class_map)
        rows.append({**base, "method": "full_cp", "score": "lac", "split_ratio": None, "cv_k": None,
                     "coverage": coverage_classification(y_idx_query, res.keep),
                     "mean_excess_size": mean_excess_size(res.keep), "singleton_rate": singleton_rate(res.keep),
                     "empty_rate": empty_rate(res.keep),
                     "missing_class_calls": res.missing_class_calls, "n_passes": res.n_passes, "wall_seconds": wall})

        for j in range(len(query_y)):
            for y_idx, label in enumerate(class_map.classes_):
                h4_rows.append({
                    "dataset": dataset, "model": model, "n": n, "repeat": repeat, "alpha": alpha,
                    "test_idx": j, "planted_label": label,
                    "planted_proba": float(planted_proba[j, y_idx]),
                    "is_true_label": bool(y_idx == y_idx_query[j]),
                })

    df = pd.DataFrame(rows)
    df["passes_executed"] = _passes_executed(algo, misses_before, rows)
    return df, pd.DataFrame(h4_rows)


# ---------------------------------------------------------------------------
# Chunk execution (resumable)
# ---------------------------------------------------------------------------


def build_algorithm(
    model: str, task: str, device: str, class_map: Optional[ClassMap] = None, seed: int = 0,
    cache: bool = False,
):
    kw = {"class_map": class_map, "seed": seed, "cache": cache}
    if model in _TFM_BACKENDS:
        kw["device"] = device
        if model == "tabpfn":
            kw["model_version"] = "v3.5"
    return get_algorithm(model, task, **kw)


def run_chunk(
    spec: ChunkSpec, X: np.ndarray, y: np.ndarray, cfg: dict, device: str,
    class_map: Optional[ClassMap] = None, root: Path = RESULTS_ROOT,
) -> None:
    """Run every repeat in ``spec`` against the full (X, y) for its dataset,
    skipping repeats whose result file already exists and loads. Each
    repeat uses ``data.split`` with ``repeat_seed=repeat`` (the plan's "repeat
    r uses seed r"), so it draws its own train/test rows. Each repeat is
    written atomically, so a kill mid-chunk leaves completed repeats intact
    and the rerun only redoes the missing ones.
    """
    meta = run_meta(device)
    algo = build_algorithm(
        spec.model, spec.task, device, class_map=class_map, seed=0,
        cache=bool(cfg.get("forward_pass_cache")),
    )

    for repeat in spec.repeats:
        algo.clear_cache()  # repeats stay independent and memory stays bounded
        # A fresh, repeat-seeded RNG (not a stream shared across repeats), so
        # a resumed chunk draws the exact same APS randomisation per repeat
        # as an uninterrupted run -- order of execution must not matter.
        rng = np.random.default_rng(repeat)
        if spec.kind == "full_cp":
            out_path = full_cp_path(spec.dataset, spec.model, spec.n, repeat, root)
            h4_out_path = h4_path(spec.dataset, spec.model, spec.n, repeat, root)
            if _loadable(out_path) and _loadable(h4_out_path):
                continue
            parts = split_dataset(
                X, y, n=spec.n, repeat_seed=repeat, task=spec.task,
                max_test=cfg["max_test_rows"], full_cp_m=cfg["full_cp"]["m_test_points"],
            )
            rows_df, h4_df = run_full_cp_repeat(
                algo, parts["train_X"], parts["train_y"], parts["full_cp_X"], parts["full_cp_y"],
                class_map, cfg, spec.n, repeat, meta, spec.dataset, spec.model,
            )
            atomic_write_parquet(rows_df, out_path)
            atomic_write_parquet(h4_df, h4_out_path)
        else:
            out_path = result_path(spec.dataset, spec.model, spec.n, repeat, root)
            if _loadable(out_path):
                continue
            parts = split_dataset(
                X, y, n=spec.n, repeat_seed=repeat, task=spec.task, max_test=cfg["max_test_rows"],
            )
            rows_df = run_main_repeat(
                algo, spec.task, parts["train_X"], parts["train_y"], parts["test_X"], parts["test_y"],
                cfg, spec.n, repeat, meta, spec.dataset, spec.model, class_map=class_map, rng=rng,
            )
            atomic_write_parquet(rows_df, out_path)
