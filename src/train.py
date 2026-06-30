"""
Training script — run locally or triggered by GitHub Actions CI/CD.
Usage: python src/train.py
"""

import os
import sys
import json

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from src.data import generate_dataset, train_test_split
from src.model import EnergyPriceModel

MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "model_artifacts")

THRESHOLDS = {
    "R2":   0.85,
    "MAE":  5.0,
    "MAPE": 15.0,
}


def train_and_evaluate():
    print("=" * 50)
    print("  ML CI/CD PIPELINE — TRAINING")
    print("=" * 50)

    # 1. Data
    print("\n[1/4] Generating dataset...")
    X, y = generate_dataset(n_samples=2000)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
    print(f"      Train: {len(X_train):,}  |  Test: {len(X_test):,}")

    # 2. Train
    print("\n[2/4] Training model...")
    model = EnergyPriceModel(n_estimators=100, max_depth=4)
    model.train(X_train, y_train)
    print("      Done.")

    # 3. Evaluate
    print("\n[3/4] Evaluating...")
    metrics = model.evaluate(X_test, y_test)
    for k, v in metrics.items():
        print(f"      {k:6s} = {v}")

    # 4. Quality gate
    print("\n[4/4] Quality gate...")
    passed = True
    for metric, threshold in THRESHOLDS.items():
        ok = (metrics[metric] >= threshold if metric == "R2"
              else metrics[metric] <= threshold)
        status = "PASS" if ok else "FAIL"
        print(f"      [{status}] {metric} = {metrics[metric]}  (threshold: {threshold})")
        if not ok:
            passed = False

    if not passed:
        print("\nQuality gate FAILED — model not saved.")
        sys.exit(1)

    # 5. Save
    model.save(MODEL_DIR)
    print(f"\nModel saved to: {MODEL_DIR}/")
    print("=" * 50)
    print("  TRAINING COMPLETE")
    print("=" * 50)
    return metrics


if __name__ == "__main__":
    train_and_evaluate()
