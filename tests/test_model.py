"""
Unit & integration tests for EnergyPriceModel.
Run: pytest tests/ -v
"""

import pytest
import numpy as np
import os
import tempfile
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from src.model import EnergyPriceModel, FEATURE_NAMES
from src.data import generate_dataset, train_test_split


# ── Fixtures ──────────────────────────────────────────────────────────────────
@pytest.fixture(scope="module")
def dataset():
    X, y = generate_dataset(n_samples=500, random_state=42)
    return train_test_split(X, y, test_size=0.2)


@pytest.fixture(scope="module")
def trained_model(dataset):
    X_train, _, y_train, _ = dataset
    model = EnergyPriceModel(n_estimators=50, max_depth=3)
    model.train(X_train, y_train)
    return model


# ── Data tests ────────────────────────────────────────────────────────────────
class TestData:
    def test_dataset_shape(self, dataset):
        X_train, X_test, y_train, y_test = dataset
        assert X_train.shape[1] == len(FEATURE_NAMES), "Wrong number of features"
        assert len(X_train) == len(y_train)
        assert len(X_test) == len(y_test)

    def test_feature_ranges(self, dataset):
        X_train, _, _, _ = dataset
        assert X_train[:, 2].max() <= 23, "Hour out of range"
        assert X_train[:, 3].max() <= 6,  "Weekday out of range"

    def test_target_positive(self, dataset):
        _, _, y_train, _ = dataset
        assert (y_train > 0).all(), "Energy price must be positive"

    def test_train_test_split_ratio(self, dataset):
        X_train, X_test, _, _ = dataset
        total = len(X_train) + len(X_test)
        assert abs(len(X_test) / total - 0.2) < 0.01


# ── Model tests ───────────────────────────────────────────────────────────────
class TestModel:
    def test_model_trains(self, trained_model):
        assert trained_model.is_trained

    def test_predict_shape(self, trained_model, dataset):
        _, X_test, _, _ = dataset
        preds = trained_model.predict(X_test)
        assert preds.shape == (len(X_test),)

    def test_predict_single(self, trained_model):
        features = [25.0, 60.0, 14, 1, 15.0, 800.0]
        result = trained_model.predict_single(features)
        assert isinstance(result, float)
        assert 0 < result < 200, f"Unrealistic prediction: {result}"

    def test_predict_before_train_raises(self):
        model = EnergyPriceModel()
        with pytest.raises(RuntimeError, match="must be trained"):
            model.predict(np.array([[1, 2, 3, 4, 5, 6]]))

    def test_wrong_feature_count_raises(self):
        model = EnergyPriceModel()
        with pytest.raises(ValueError, match="features"):
            model.train(np.ones((10, 3)), np.ones(10))

    def test_predictions_are_positive(self, trained_model, dataset):
        _, X_test, _, _ = dataset
        preds = trained_model.predict(X_test)
        assert (preds > 0).all()

    def test_predictions_vary(self, trained_model, dataset):
        """Model should not always predict the same value."""
        _, X_test, _, _ = dataset
        preds = trained_model.predict(X_test)
        assert preds.std() > 1.0, "Model predicts constant values"


# ── Metrics tests ─────────────────────────────────────────────────────────────
class TestMetrics:
    def test_evaluate_returns_all_metrics(self, trained_model, dataset):
        _, X_test, _, y_test = dataset
        metrics = trained_model.evaluate(X_test, y_test)
        assert set(metrics.keys()) == {"MAE", "RMSE", "R2", "MAPE"}

    def test_r2_acceptable(self, trained_model, dataset):
        _, X_test, _, y_test = dataset
        metrics = trained_model.evaluate(X_test, y_test)
        assert metrics["R2"] > 0.70, f"R² too low: {metrics['R2']}"

    def test_mae_reasonable(self, trained_model, dataset):
        _, X_test, _, y_test = dataset
        metrics = trained_model.evaluate(X_test, y_test)
        assert metrics["MAE"] < 10.0, f"MAE too high: {metrics['MAE']}"


# ── Serialization tests ───────────────────────────────────────────────────────
class TestSerialization:
    def test_save_and_load(self, trained_model, dataset):
        _, X_test, _, y_test = dataset
        original_preds = trained_model.predict(X_test)

        with tempfile.TemporaryDirectory() as tmpdir:
            trained_model.save(tmpdir)

            # Check files exist
            assert os.path.exists(os.path.join(tmpdir, "model.joblib"))
            assert os.path.exists(os.path.join(tmpdir, "metadata.json"))

            # Load and compare
            loaded = EnergyPriceModel.load(tmpdir)
            loaded_preds = loaded.predict(X_test)

        np.testing.assert_array_almost_equal(original_preds, loaded_preds, decimal=6)

    def test_loaded_model_is_trained(self, trained_model):
        with tempfile.TemporaryDirectory() as tmpdir:
            trained_model.save(tmpdir)
            loaded = EnergyPriceModel.load(tmpdir)
            assert loaded.is_trained
