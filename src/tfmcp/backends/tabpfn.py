"""TabPFN-3.5 and TabPFN v2 backend (Colab only; import-guarded).

API confirmed by reading the installed ``tabpfn==9.2.0`` source
(``inspect.getsource``, issue #5 discovery), not by guessing:

- ``TabPFNClassifier``/``TabPFNRegressor`` take ``random_state`` directly, and
  it is a plain mutable attribute (``self.random_state = random_state``), so
  the seed can be reset on an already-constructed, already-weight-loaded
  instance without reloading the checkpoint.
- ``n_estimators="auto"`` is the package default (ensemble size); an explicit
  int is never overridden. No separate "disable subsampling" flag exists:
  the package does not subsample context rows by default (``SUBSAMPLE_SAMPLES``
  in ``inference_config`` is ``None`` unless set), so nothing to disable.
- ``TabPFNClassifier.create_default_for_version(ModelVersion.V3_5)`` (and
  ``.V2`` for the symmetry audit) selects the checkpoint; ``model_path="auto"``
  on the plain constructor would instead resolve to whatever the installed
  package calls its current default, which may silently drift across
  versions, so the wrapper always names the version explicitly.
- ``predict(output_type="main", quantiles=[...])`` returns one dict with
  ``mean``/``median``/``mode``/``quantiles`` from a single forward pass.
  ``predict_proba(X)`` returns probabilities ordered by ``classes_``.
- No "row signature" control exists anywhere in this installed version's
  source (grepped exhaustively for signature/exchangeable/permutation/
  positional-id terms): the pilot plan's own pre-agreed contingency applies
  ("report the default-pipeline audit only for that model").

**Known limitation, unverified as of issue #5:** actually calling ``.fit()``
downloads model weights gated behind a Prior Labs license acceptance and a
``TABPFN_TOKEN`` (from https://ux.priorlabs.ai, distinct from ``HF_TOKEN``).
Without that token this module is correct by source inspection only; no
``fit_predict`` call has been empirically run. Do not treat the acceptance
checks in issue #5 as passed for this backend until a live run confirms it.
"""
from __future__ import annotations

from typing import Any, Dict

import numpy as np

from ..algorithm import Algorithm, Prediction

# One (version, device) -> estimator instance per process: construction
# resolves and loads the checkpoint, so it happens at most once per process
# and every fit_predict call re-fits the context on the same instance.
_MODEL_CACHE: Dict[tuple, Any] = {}


def _get_model(task: str, version: str, device: str, n_estimators):
    key = (task, version, device, n_estimators)
    if key in _MODEL_CACHE:
        return _MODEL_CACHE[key]

    from tabpfn import ModelVersion, TabPFNClassifier, TabPFNRegressor

    cls = TabPFNClassifier if task == "classification" else TabPFNRegressor
    overrides: Dict[str, Any] = {"device": device}
    if n_estimators is not None:
        overrides["n_estimators"] = n_estimators
    model = cls.create_default_for_version(ModelVersion(version), **overrides)
    _MODEL_CACHE[key] = model
    return model


class TabPFNAlgorithm(Algorithm):
    """TabPFN-3.5 (primary) or TabPFN v2 (symmetry audit only)."""

    def __init__(
        self,
        task: str,
        model_version: str = "v3_5",
        device: str = "cpu",
        n_estimators=None,
        **kw,
    ) -> None:
        super().__init__(**kw)
        self.task = task
        self.model_version = model_version
        self.device = device
        self.n_estimators = n_estimators

    def _model(self):
        return _get_model(self.task, self.model_version, self.device, self.n_estimators)

    def _reset_seed(self) -> None:
        self._model().random_state = self.seed

    def _fit_predict_regression(self, ctx_X, ctx_y, query_X) -> Prediction:
        model = self._model()
        model.fit(ctx_X, ctx_y)
        out = model.predict(query_X, output_type="main", quantiles=list(self.quantile_levels))
        quantiles = {
            level: np.asarray(out["quantiles"][i])
            for i, level in enumerate(self.quantile_levels)
        }
        median = quantiles.get(0.5, np.asarray(out["median"]))
        return Prediction(median=median, quantiles=quantiles)

    def _fit_predict_classification(self, ctx_X, ctx_y, query_X) -> Prediction:
        if self.class_map is None:
            raise ValueError("TabPFNAlgorithm requires a ClassMap")
        model = self._model()
        model.fit(ctx_X, ctx_y)
        raw_proba = model.predict_proba(query_X)
        proba = np.zeros((query_X.shape[0], self.class_map.n_classes))
        for j, c in enumerate(model.classes_):
            proba[:, self.class_map.index_[c]] = raw_proba[:, j]
        missing = set(self.class_map.classes_) - set(model.classes_)
        return Prediction(proba=proba, missing_class_calls=1 if missing else 0)
