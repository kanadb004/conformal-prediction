"""Synthetic sanity sets (tests 1 and 3) and the OpenML data layer (issue #3)."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import yaml
from sklearn.model_selection import train_test_split

N_SYNTH_FEATURES = 5
N_SYNTH_CLASSES = 5
_TRUE_CLF_SEED = 20261020  # fixes the "known" multinomial-logistic model


def make_synthetic_regression(
    n_train: int, n_test: int, seed: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """y = sin(x1) + x2^2 + heteroscedastic Gaussian noise, 5 features."""
    rng = np.random.default_rng(seed)
    n = n_train + n_test
    X = rng.normal(size=(n, N_SYNTH_FEATURES))
    mean = np.sin(X[:, 0]) + X[:, 1] ** 2
    noise_scale = 0.3 + 0.5 * np.abs(X[:, 2])
    y = mean + rng.normal(size=n) * noise_scale
    return X[:n_train], y[:n_train], X[n_train:], y[n_train:]


def _true_classification_params(
    n_features: int = N_SYNTH_FEATURES, n_classes: int = N_SYNTH_CLASSES
):
    rng = np.random.default_rng(_TRUE_CLF_SEED)
    W = rng.normal(scale=1.0, size=(n_features, n_classes))
    b = rng.normal(scale=0.5, size=n_classes)
    return W, b


def make_synthetic_classification(
    n_train: int, n_test: int, seed: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """5 classes from a known multinomial-logistic model, 5 features."""
    rng = np.random.default_rng(seed)
    W, b = _true_classification_params()
    n = n_train + n_test
    X = rng.normal(size=(n, N_SYNTH_FEATURES))
    logits = X @ W + b
    logits = logits - logits.max(axis=1, keepdims=True)
    probs = np.exp(logits)
    probs /= probs.sum(axis=1, keepdims=True)
    y = np.array([rng.choice(N_SYNTH_CLASSES, p=probs[i]) for i in range(n)])
    return X[:n_train], y[:n_train], X[n_train:], y[n_train:]


# ---------------------------------------------------------------------------
# OpenML data layer
# ---------------------------------------------------------------------------

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")
DATASETS_YAML = Path("configs/datasets.yaml")


def load_datasets_config(path: Path = DATASETS_YAML) -> Dict:
    with open(path) as f:
        return yaml.safe_load(f)


def load_openml_dataset(name: str, dataset_id: int) -> Tuple[np.ndarray, np.ndarray]:
    """Download (cached) an OpenML dataset by id; ordinal-encode categoricals,
    leave NaN as NaN. Returns (X, y) with X as float64.
    """
    cache_path = PROCESSED_DIR / f"{name}.npz"
    if cache_path.exists():
        with np.load(cache_path, allow_pickle=True) as data:
            return data["X"].astype(np.float64), data["y"]

    import openml

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    openml.config.set_root_cache_directory(str(RAW_DIR.resolve()))

    ds = openml.datasets.get_dataset(dataset_id, download_data=True)
    X_df, y, categorical_indicator, _ = ds.get_data(target=ds.default_target_attribute)
    X_df = X_df.copy()
    for col, is_cat in zip(X_df.columns, categorical_indicator):
        if is_cat:
            codes = X_df[col].astype("category").cat.codes.astype(np.float64)
            X_df[col] = codes.replace(-1.0, np.nan)
        else:
            X_df[col] = X_df[col].astype(np.float64)
    X = X_df.to_numpy(dtype=np.float64)
    y_arr = y.to_numpy() if hasattr(y, "to_numpy") else np.asarray(y)

    np.savez(cache_path, X=X, y=y_arr)
    return X, y_arr


def split(
    X: np.ndarray,
    y: np.ndarray,
    n: int,
    repeat_seed: int,
    task: str,
    max_test: int = 500,
    full_cp_m: int = 40,
) -> Dict[str, np.ndarray]:
    """n context rows (stratified for classification); up to max_test held-out
    rows from the remainder (seeded by repeat_seed); the full-CP test set is
    the first full_cp_m rows of that test set. Repeat r uses seed r.
    """
    idx = np.arange(len(y))
    stratify = y if task == "classification" else None
    train_idx, rest_idx = train_test_split(
        idx, train_size=n, random_state=repeat_seed, stratify=stratify
    )
    rng = np.random.RandomState(repeat_seed)
    rest_idx = rest_idx.copy()
    rng.shuffle(rest_idx)
    test_idx = rest_idx[:max_test]
    full_cp_idx = test_idx[:full_cp_m]
    return {
        "train_X": X[train_idx],
        "train_y": y[train_idx],
        "test_X": X[test_idx],
        "test_y": y[test_idx],
        "full_cp_X": X[full_cp_idx],
        "full_cp_y": y[full_cp_idx],
    }
