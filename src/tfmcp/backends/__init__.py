"""Registry of model backends behind the algorithm wrapper A."""
from __future__ import annotations

from typing import Any

from ..algorithm import Algorithm, ClassMap


def get_algorithm(name: str, task: str, class_map: ClassMap = None, **cfg: Any) -> Algorithm:
    """Construct a backend by name ("ridge", "logistic", "tabpfn", "tabicl")."""
    if name == "ridge":
        from .sklearn import RidgeAlgorithm

        return RidgeAlgorithm(class_map=class_map, **cfg)
    if name == "logistic":
        from .sklearn import LogisticAlgorithm

        return LogisticAlgorithm(class_map=class_map, **cfg)
    if name == "tabpfn":
        from .tabpfn import TabPFNAlgorithm

        return TabPFNAlgorithm(task=task, class_map=class_map, **cfg)
    if name == "tabicl":
        from .tabicl import TabICLAlgorithm

        return TabICLAlgorithm(task=task, class_map=class_map, **cfg)
    raise ValueError(f"unknown backend: {name!r}")
