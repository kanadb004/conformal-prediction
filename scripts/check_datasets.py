#!/usr/bin/env python
"""Verify the 8 OpenML tasks against configs/datasets.yaml.

Checks, per dataset:
  - OpenML's reported name, row count, feature count (including the target
    column, OpenML's convention) and class count match the YAML exactly.
  - the actual download, cached and loaded, has the same row/feature counts.
  - split(..., n=200, ...) leaves >= 300 test rows (the issue #3 acceptance
    criterion), and is deterministic across two calls with the same seed.

Any mismatch against the YAML stops here and reports it; datasets are never
substituted.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from tfmcp.data import load_datasets_config, load_openml_dataset, split  # noqa: E402


def check_one(entry: dict) -> list:
    import openml

    problems = []
    name = entry["name"]
    did = entry["openml_dataset_id"]

    ds = openml.datasets.get_dataset(did, download_data=False, download_qualities=True)
    if ds.name != name:
        problems.append(f"name mismatch: OpenML reports {ds.name!r}, expected {name!r}")

    q = ds.qualities
    checks = [
        ("rows", "NumberOfInstances", entry["expected_rows"]),
        ("features", "NumberOfFeatures", entry["expected_features"]),
        ("classes", "NumberOfClasses", entry["expected_classes"]),
    ]
    for label, qkey, expected in checks:
        actual = q.get(qkey)
        if actual is None or int(actual) != int(expected):
            problems.append(f"{label} mismatch: OpenML qualities={actual}, expected={expected}")

    if problems:
        return problems  # don't bother downloading the full data if metadata is already off

    X, y = load_openml_dataset(name, did)
    if X.shape[0] != entry["expected_rows"]:
        problems.append(f"downloaded row count {X.shape[0]} != expected {entry['expected_rows']}")
    if X.shape[1] != entry["expected_features"] - 1:
        problems.append(
            f"downloaded feature count {X.shape[1]} != expected "
            f"{entry['expected_features'] - 1} (target column excluded)"
        )

    s1 = split(X, y, n=200, repeat_seed=0, task=entry["task"])
    s2 = split(X, y, n=200, repeat_seed=0, task=entry["task"])
    # allclose(equal_nan=True): some datasets (e.g. eucalyptus) carry real
    # NaN features, and NaN != NaN would otherwise flag an identical split
    # as nondeterministic.
    if not (
        np.allclose(s1["train_X"], s2["train_X"], equal_nan=True)
        and np.allclose(s1["test_X"], s2["test_X"], equal_nan=True)
    ):
        problems.append("split(..., repeat_seed=0) is not deterministic")
    if len(s1["test_y"]) < 300:
        problems.append(f"test rows at n=200 is {len(s1['test_y'])}, expected >= 300")

    return problems


def main() -> int:
    config = load_datasets_config()
    any_problem = False
    for entry in config["datasets"]:
        problems = check_one(entry)
        if problems:
            any_problem = True
            print(f"[FAIL] {entry['name']} (dataset id {entry['openml_dataset_id']}):")
            for p in problems:
                print(f"    - {p}")
        else:
            print(f"[OK]   {entry['name']}")

    if any_problem:
        print(
            "\nDataset check failed. Per the pilot implementation handoff: stop and ask "
            "the user; do not substitute datasets or adjust expectations silently."
        )
        return 1
    print("\nAll 8 datasets verified against configs/datasets.yaml.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
