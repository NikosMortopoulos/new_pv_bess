"""Corrected point forecaster of the settled imbalance price pi_IMB (deliverable A).

HistGradientBoostingRegressor on the leak-safe, gate-causal T-70 FeatureSpace.
Fitted on TRAIN (Jan-Jul 2025), frozen for the strictly later TEST (Oct-Dec 2025).
Predicts pi_IMB over the forward IDA block for the receding-horizon controller.
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from features import FeatureSpace, GATE_STEPS


class PointForecaster:
    def __init__(self, fs: FeatureSpace):
        self.fs = fs
        self.L = fs.L
        self.model: HistGradientBoostingRegressor | None = None

    def fit(self, train_days, day_start_fn):
        X, y, _ = self.fs.build_samples(train_days, day_start_fn, target="price")
        self.model = HistGradientBoostingRegressor(
            loss="absolute_error", max_iter=500, learning_rate=0.05,
            max_depth=5, min_samples_leaf=60, l2_regularization=1.0,
            early_stopping=False, random_state=0,
        )
        self.model.fit(X, y)
        self._train_shape = X.shape
        return self

    def predict_block(self, day_start, g):
        """pi_IMB forecast for delivery steps [g, L) anchored at gate g."""
        X, _ = self.fs.block_features(day_start, g, self.L)
        return self.model.predict(X)
