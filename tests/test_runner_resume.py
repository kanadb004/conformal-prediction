"""Issue #7 acceptance: kill mid-chunk, rerun, identical output (sklearn backend)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tfmcp import runner

N_CTX = 30
N_TOTAL = 400  # dataset rows: enough for n=30 context + up to 100 test rows


def _toy_regression_dataset(seed: int = 0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(N_TOTAL, 4))
    y = np.sin(X[:, 0]) + 0.5 * X[:, 1] ** 2 + 0.1 * rng.normal(size=N_TOTAL)
    return X, y


def _cfg():
    return {
        "models": ["ridge"],
        "alpha_levels": [0.10, 0.20],
        "n_levels": [N_CTX],
        "repeats_by_n": {N_CTX: 4},
        "split_ratios": [0.2, 0.5],
        "cv_k_levels": [5],
        "cross_cqr_k": 5,
        "icj_plus_max_n": N_CTX,
        "full_cp": {"n_levels": [], "repeats": 0, "m_test_points": 10},
        "max_test_rows": 50,
    }


def _spec():
    return runner.ChunkSpec(
        dataset="toy", model="ridge", task="regression", n=N_CTX,
        kind="main", repeat_start=0, repeat_end=4,
    )


def _read_all(root: Path, spec: runner.ChunkSpec) -> dict:
    return {
        r: pd.read_parquet(runner.result_path(spec.dataset, spec.model, spec.n, r, root))
        for r in spec.repeats
    }


def test_resume_after_kill_mid_chunk_matches_clean_run(tmp_path, monkeypatch):
    X, y = _toy_regression_dataset()
    cfg = _cfg()
    spec = _spec()

    clean_root = tmp_path / "clean"
    runner.run_chunk(spec, X, y, cfg, device="cpu", root=clean_root)
    clean = _read_all(clean_root, spec)
    assert set(clean.keys()) == {0, 1, 2, 3}

    resumed_root = tmp_path / "resumed"
    calls = {"n": 0}
    real_write = runner.atomic_write_parquet

    def _flaky_write(df, path):
        real_write(df, path)
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("simulated kill mid-chunk")

    monkeypatch.setattr(runner, "atomic_write_parquet", _flaky_write)
    with pytest.raises(RuntimeError, match="simulated kill"):
        runner.run_chunk(spec, X, y, cfg, device="cpu", root=resumed_root)

    completed_before_kill = {
        r for r in spec.repeats if runner.result_path(spec.dataset, spec.model, spec.n, r, resumed_root).exists()
    }
    assert 0 < len(completed_before_kill) < 4

    monkeypatch.setattr(runner, "atomic_write_parquet", real_write)
    runner.run_chunk(spec, X, y, cfg, device="cpu", root=resumed_root)
    resumed = _read_all(resumed_root, spec)

    assert set(resumed.keys()) == set(clean.keys())
    for r in spec.repeats:
        # wall_seconds is a timing measurement, not a deterministic output.
        pd.testing.assert_frame_equal(
            clean[r].drop(columns=["wall_seconds"]),
            resumed[r].drop(columns=["wall_seconds"]),
        )


def test_list_chunks_covers_main_and_full_cp(tmp_path):
    datasets_cfg = {
        "datasets": [
            {"name": "reg_a", "task": "regression", "expected_classes": 0},
            {"name": "clf_a", "task": "classification", "expected_classes": 4},
        ]
    }
    cfg = {
        "models": ["tabpfn"],
        "alpha_levels": [0.05, 0.10, 0.20],
        "n_levels": [50, 100],
        "repeats_by_n": {50: 20, 100: 10},
        "split_ratios": [0.2, 0.3, 0.5],
        "cv_k_levels": [5, 10],
        "cross_cqr_k": 10,
        "icj_plus_max_n": 100,
        "full_cp": {"n_levels": [50, 100], "repeats": 10, "m_test_points": 20},
        "max_test_rows": 500,
        "chunk_minutes_budget": 45,
    }
    timing_table = {
        ("tabpfn", "regression", 50): 1.0,
        ("tabpfn", "regression", 100): 1.0,
        ("tabpfn", "classification", 50): 0.9,
        ("tabpfn", "classification", 100): 0.9,
    }
    rows = runner.list_chunks(cfg, datasets_cfg, timing_table)
    kinds = {spec.kind for spec, _ in rows}
    assert kinds == {"main", "full_cp"}
    for spec, minutes in rows:
        assert minutes <= cfg["chunk_minutes_budget"] + 1e-6 or len(spec.repeats) == 1
        assert spec.repeat_start < spec.repeat_end
