"""TabICLv2 backend (Colab only; import-guarded).

API confirmed by reading the installed ``tabicl`` source and by one
empirical CPU fit at n=20 (issue #5 discovery):

- ``TabICLClassifier``/``TabICLRegressor`` take ``random_state`` directly
  (a plain mutable attribute, ``self.random_state = random_state``), default
  checkpoint ``tabicl-classifier-v2-20260212.ckpt`` /
  ``tabicl-regressor-v2-20260212.ckpt`` -- this already is "TabICLv2" per
  the pilot plan, no version selection needed. No separate license gate
  (unlike TabPFN): ``allow_auto_download=True`` downloads the checkpoint
  without a token.
- ``n_estimators`` (default 8) is the ensemble size; there is no context
  row-subsampling parameter to disable -- ``feat_shuffle_method``/
  ``class_shuffle_method`` are per-estimator diversity, not row
  subsampling, so nothing needs turning off there.
- ``predict_proba(X)`` returns probabilities ordered by ``classes_``,
  verified empirically to sum to 1.
- Quantiles use ``predict(X, output_type=["median", "quantiles"],
  alphas=[...])`` -> a dict, **not** a ``quantiles=`` keyword (the handoff
  doc's guessed name was wrong; confirmed by a live ``TypeError`` and by the
  source's actual parameter name).
"""
from __future__ import annotations

from typing import Any, Dict

import numpy as np

from ..algorithm import Algorithm, Prediction

_MODEL_CACHE: Dict[tuple, Any] = {}


def _get_model(task: str, device: str, n_estimators):
    key = (task, device, n_estimators)
    if key in _MODEL_CACHE:
        return _MODEL_CACHE[key]

    from tabicl import TabICLClassifier, TabICLRegressor

    cls = TabICLClassifier if task == "classification" else TabICLRegressor
    kwargs: Dict[str, Any] = {"device": device}
    if n_estimators is not None:
        kwargs["n_estimators"] = n_estimators
    model = cls(**kwargs)
    _MODEL_CACHE[key] = model
    return model


class TabICLAlgorithm(Algorithm):
    """TabICLv2 (robustness check, and CQR source when it has quantiles)."""

    def __init__(self, task: str, device: str = "cpu", n_estimators=None, **kw) -> None:
        super().__init__(**kw)
        self.task = task
        self.device = device
        self.n_estimators = n_estimators

    def _model(self):
        return _get_model(self.task, self.device, self.n_estimators)

    def _reset_seed(self) -> None:
        self._model().random_state = self.seed

    def _fit_predict_regression(self, ctx_X, ctx_y, query_X) -> Prediction:
        model = self._model()
        model.fit(ctx_X, ctx_y)
        out = model.predict(
            query_X, output_type=["median", "quantiles"], alphas=list(self.quantile_levels)
        )
        quantiles = {
            level: np.asarray(out["quantiles"][:, i])
            for i, level in enumerate(self.quantile_levels)
        }
        median = quantiles.get(0.5, np.asarray(out["median"]))
        return Prediction(median=median, quantiles=quantiles)

    def _fit_predict_classification(self, ctx_X, ctx_y, query_X) -> Prediction:
        if self.class_map is None:
            raise ValueError("TabICLAlgorithm requires a ClassMap")
        model = self._model()
        model.fit(ctx_X, ctx_y)
        raw_proba = model.predict_proba(query_X)
        proba = np.zeros((query_X.shape[0], self.class_map.n_classes))
        for j, c in enumerate(model.classes_):
            proba[:, self.class_map.index_[c]] = raw_proba[:, j]
        missing = set(self.class_map.classes_) - set(model.classes_)
        return Prediction(proba=proba, missing_class_calls=1 if missing else 0)
