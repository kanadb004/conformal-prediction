"""Tests 1-2 backend: scikit-learn Ridge and LogisticRegression.

Local machine is CPU-only; scikit-learn never touches an accelerator, so no
device argument is needed here.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression, Ridge

from ..algorithm import Algorithm, Prediction


class RidgeAlgorithm(Algorithm):
    """Ridge regression; quantiles = pred +/- z*sigma_hat of train residuals."""

    task = "regression"

    def __init__(self, alpha: float = 1.0, **kw) -> None:
        super().__init__(**kw)
        self.ridge_alpha = alpha

    def _reset_seed(self) -> None:
        np.random.seed(self.seed)

    def _fit_predict_regression(self, ctx_X, ctx_y, query_X) -> Prediction:
        model = Ridge(alpha=self.ridge_alpha, random_state=self.seed)
        model.fit(ctx_X, ctx_y)
        train_pred = model.predict(ctx_X)
        resid = ctx_y - train_pred
        sigma = float(np.std(resid, ddof=1)) if len(resid) > 1 else 0.0
        pred = model.predict(query_X)
        quantiles = {}
        for level in self.quantile_levels:
            z = float(norm.ppf(level)) if 0.0 < level < 1.0 else 0.0
            quantiles[level] = pred + z * sigma
        return Prediction(median=pred.copy(), quantiles=quantiles)


class LogisticAlgorithm(Algorithm):
    """Multinomial logistic regression classifier."""

    task = "classification"

    def __init__(self, max_iter: int = 1000, **kw) -> None:
        super().__init__(**kw)
        self.max_iter = max_iter

    def _reset_seed(self) -> None:
        np.random.seed(self.seed)

    def _fit_predict_classification(self, ctx_X, ctx_y, query_X) -> Prediction:
        if self.class_map is None:
            raise ValueError("LogisticAlgorithm requires a ClassMap")
        model = LogisticRegression(max_iter=self.max_iter, random_state=self.seed)
        model.fit(ctx_X, ctx_y)
        raw_proba = model.predict_proba(query_X)
        proba = np.zeros((query_X.shape[0], self.class_map.n_classes))
        for j, c in enumerate(model.classes_):
            proba[:, self.class_map.index_[c]] = raw_proba[:, j]
        missing = set(self.class_map.classes_) - set(model.classes_)
        return Prediction(proba=proba, missing_class_calls=1 if missing else 0)
