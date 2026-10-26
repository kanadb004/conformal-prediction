"""Issue #21: configs/pilot_lite.yaml's run_order is the pilot-lite grid of the amendment."""
from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest

from tfmcp import runner
from tfmcp.data import load_datasets_config

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def lite():
    cfg = runner.load_pilot_config(str(ROOT / "configs/pilot_lite.yaml"))
    datasets_cfg = load_datasets_config(ROOT / "configs/datasets.yaml")
    table = runner.load_timing_table(str(ROOT / "results/tables/timing.json"))
    return cfg, runner.list_run_order(cfg, datasets_cfg, table)


def test_run_order_has_36_chunks_in_tier_order(lite):
    _, rows = lite
    specs = [s for s, _ in rows]
    assert len(specs) == 36
    keys = [(s.model, s.n, s.kind, s.repeat_start, s.repeat_end) for s in specs]
    tiers = [
        (8, ("tabpfn", 50, "main", 0, 5)), (8, ("tabpfn", 50, "main", 5, 10)),
        (8, ("tabpfn", 100, "main", 0, 10)), (4, ("tabpfn", 50, "full_cp", 0, 3)),
        (8, ("tabicl", 50, "main", 0, 5)),
    ]
    pos = 0
    for count, key in tiers:
        assert keys[pos:pos + count] == [key] * count
        pos += count


def test_every_dataset_is_covered_equally_in_each_main_tier(lite):
    _, rows = lite
    main = [s for s, _ in rows if s.kind == "main"]
    per_cell = Counter((s.dataset, s.model, s.n) for s in main)
    assert set(per_cell.values()) == {1, 2}  # n=50 TabPFN has two 5-repeat chunks
    assert len({s.dataset for s in main}) == 8
    assert {s.task for s, _ in rows if s.kind == "full_cp"} == {"classification"}
    # Regression datasets come first within a tier.
    first_tier = [s.task for s, _ in rows[:8]]
    assert first_tier == ["regression"] * 4 + ["classification"] * 4


def test_repeats_match_config(lite):
    cfg, rows = lite
    for spec, _ in rows:
        total = cfg["full_cp"]["repeats"] if spec.kind == "full_cp" else cfg["repeats_by_n"][spec.n]
        assert spec.repeat_end <= total


def test_cache_makes_estimate_the_unique_pass_count(lite):
    cfg, rows = lite
    assert cfg["forward_pass_cache"] is True
    assert runner.count_passes_main("regression", 50, cfg, include_jackknife=50 <= cfg["icj_plus_max_n"]) == 71
    assert runner.count_passes_main("classification", 100, cfg, include_jackknife=100 <= cfg["icj_plus_max_n"]) == 21
    total_min = sum(m for _, m in rows)
    session_a = sum(m for s, m in rows[:16])
    assert 0 < session_a < total_min < 180  # under the 3 h budget, even at the measured s/pass
