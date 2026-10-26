"""Issue #7: execute one chunk of the pre-registered pilot grid, or list
every chunk with its estimated T4 minutes.

    python scripts/run_pilot.py --list-chunks
    python scripts/run_pilot.py --chunk "vehicle|tabpfn|n50|main|r0-20" --device cuda

A chunk is one (dataset, model, n) cell (or its full-CP counterpart), split
by repeat range to stay under configs/pilot.yaml's chunk_minutes_budget of
T4 time (results/tables/timing.json supplies the measured seconds/pass).
Each repeat writes its own result file and is skipped on rerun if that file
already exists and loads (see runner.run_chunk).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tfmcp import runner
from tfmcp.algorithm import ClassMap
from tfmcp.data import load_datasets_config, load_openml_dataset


def _print_chunk_list(cfg: dict, datasets_cfg: dict, timing_table: dict) -> None:
    if "run_order" in cfg:
        rows = runner.list_run_order(cfg, datasets_cfg, timing_table)
    else:
        rows = runner.list_chunks(cfg, datasets_cfg, timing_table)
    total_minutes = sum(m for _, m in rows)
    for spec, minutes in rows:
        print(f"{spec.id}\t~{minutes:.1f} min")
    print(f"\n{len(rows)} chunks, ~{total_minutes:.1f} T4-minutes (~{total_minutes / 60:.1f} hours) total")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunk", help="chunk id, as printed by --list-chunks")
    parser.add_argument("--list-chunks", action="store_true")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--pilot-config", default="configs/pilot.yaml")
    parser.add_argument("--datasets-config", default="configs/datasets.yaml")
    parser.add_argument("--results-root", default="results/runs")
    args = parser.parse_args()

    cfg = runner.load_pilot_config(args.pilot_config)
    datasets_cfg = load_datasets_config(Path(args.datasets_config))
    timing_table = runner.load_timing_table(cfg.get("timing_table", "results/tables/timing.json"))

    if args.list_chunks:
        _print_chunk_list(cfg, datasets_cfg, timing_table)
        return

    if not args.chunk:
        parser.error("pass --chunk <id> or --list-chunks")

    spec = runner.parse_chunk_id(args.chunk, runner.task_lookup(datasets_cfg))

    ds_entry = next(d for d in datasets_cfg["datasets"] if d["name"] == spec.dataset)
    X, y = load_openml_dataset(spec.dataset, ds_entry["openml_dataset_id"])
    class_map = ClassMap(y) if spec.task == "classification" else None

    runner.run_chunk(
        spec, X, y, cfg, device=args.device, class_map=class_map,
        root=Path(args.results_root),
    )
    print(f"done: {spec.id}")


if __name__ == "__main__":
    main()
