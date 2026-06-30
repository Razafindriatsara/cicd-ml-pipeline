"""
Data generation and preprocessing for Energy Price Prediction.
"""

import numpy as np
from typing import Tuple


def generate_dataset(n_samples: int = 2000, random_state: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate synthetic energy price dataset with realistic patterns.

    Features:
        temperature     — °C × 10
        humidity        — %
        hour            — 0–23
        weekday         — 0=Mon ... 6=Sun
        wind_speed      — km/h
        solar_radiation — W/m²

    Target: energy_price (EUR/MWh)
    """
    rng = np.random.RandomState(random_state)

    X = np.column_stack([
        rng.uniform(10, 100, n_samples),      # temperature
        rng.uniform(0, 100, n_samples),        # humidity
        rng.randint(0, 24, n_samples),         # hour
        rng.randint(0, 7, n_samples),          # weekday
        rng.uniform(0, 50, n_samples),         # wind_speed
        rng.uniform(0, 1000, n_samples),       # solar_radiation
    ])

    y = (
        0.3  * X[:, 0]
        + 0.1  * X[:, 1]
        - 2.0  * np.sin(2 * np.pi * X[:, 2] / 24)
        + 1.5  * (X[:, 3] < 5).astype(float)
        - 0.05 * X[:, 4]
        - 0.003 * X[:, 5]
        + rng.normal(0, 2, n_samples)
        + 30
    )

    return X, y


def train_test_split(X: np.ndarray, y: np.ndarray, test_size: float = 0.2):
    """Simple chronological train/test split."""
    split = int(len(X) * (1 - test_size))
    return X[:split], X[split:], y[:split], y[split:]
