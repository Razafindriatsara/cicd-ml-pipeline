"""
ML Model — Energy Price Predictor
Encapsulates training, prediction, evaluation, and serialization.
"""

import numpy as np
import joblib
import json
import os
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error
from typing import List, Dict, Any


FEATURE_NAMES = [
    "temperature", "humidity", "hour",
    "weekday", "wind_speed", "solar_radiation"
]


class EnergyPriceModel:
    """
    GradientBoosting model for energy price prediction.
    Wraps sklearn Pipeline with train / predict / evaluate / save / load.
    """

    def __init__(self, n_estimators: int = 100, max_depth: int = 4, random_state: int = 42):
        self.params = {
            "n_estimators": n_estimators,
            "max_depth": max_depth,
            "random_state": random_state,
        }
        self.pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("model", GradientBoostingRegressor(**self.params)),
        ])
        self.metrics: Dict[str, float] = {}
        self.is_trained = False

    # ── Training ─────────────────────────────────────────────────
    def train(self, X: np.ndarray, y: np.ndarray) -> "EnergyPriceModel":
        """Fit the model on training data."""
        if X.shape[1] != len(FEATURE_NAMES):
            raise ValueError(f"Expected {len(FEATURE_NAMES)} features, got {X.shape[1]}")
        self.pipeline.fit(X, y)
        self.is_trained = True
        return self

    # ── Prediction ───────────────────────────────────────────────
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return predictions for feature matrix X."""
        if not self.is_trained:
            raise RuntimeError("Model must be trained before predicting.")
        return self.pipeline.predict(X)

    def predict_single(self, features: List[float]) -> float:
        """Predict for a single sample (list of 6 feature values)."""
        X = np.array(features).reshape(1, -1)
        return float(self.predict(X)[0])

    # ── Evaluation ───────────────────────────────────────────────
    def evaluate(self, X: np.ndarray, y: np.ndarray) -> Dict[str, float]:
        """Compute evaluation metrics on a held-out set."""
        y_pred = self.predict(X)
        self.metrics = {
            "MAE":  round(float(mean_absolute_error(y, y_pred)), 4),
            "RMSE": round(float(mean_squared_error(y, y_pred) ** 0.5), 4),
            "R2":   round(float(r2_score(y, y_pred)), 4),
            "MAPE": round(float(np.mean(np.abs((y - y_pred) / y)) * 100), 2),
        }
        return self.metrics

    # ── Serialization ────────────────────────────────────────────
    def save(self, directory: str) -> None:
        """Save model + metadata to directory."""
        os.makedirs(directory, exist_ok=True)
        joblib.dump(self.pipeline, os.path.join(directory, "model.joblib"))
        meta = {
            "name":       "Energy Price Predictor",
            "version":    "1.0.0",
            "algorithm":  "GradientBoostingRegressor",
            "params":     self.params,
            "features":   FEATURE_NAMES,
            "target":     "energy_price_eur_mwh",
            "metrics":    self.metrics,
            "is_trained": self.is_trained,
        }
        with open(os.path.join(directory, "metadata.json"), "w") as f:
            json.dump(meta, f, indent=2)

    @classmethod
    def load(cls, directory: str) -> "EnergyPriceModel":
        """Load model from directory."""
        with open(os.path.join(directory, "metadata.json")) as f:
            meta = json.load(f)
        instance = cls(**meta["params"])
        instance.pipeline = joblib.load(os.path.join(directory, "model.joblib"))
        instance.metrics = meta.get("metrics", {})
        instance.is_trained = True
        return instance
