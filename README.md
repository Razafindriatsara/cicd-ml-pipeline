# CI/CD ML Pipeline — GitHub Actions

> Automated testing, quality gate, and deployment pipeline for a machine learning project using GitHub Actions.

![CI](https://img.shields.io/badge/CI-GitHub%20Actions-2088FF?logo=github-actions)
![Tests](https://img.shields.io/badge/Tests-16%20passed-brightgreen)
![Python](https://img.shields.io/badge/Python-3.10%20|%203.11-blue?logo=python)
![Docker](https://img.shields.io/badge/Docker-ready-2496ED?logo=docker)

---

## Pipeline Overview

```
git push → GitHub Actions triggers

  ┌─────────────────────────────────────────┐
  │  CI Workflow (ci.yml)                   │
  │                                         │
  │  [1] Checkout code                      │
  │  [2] Setup Python 3.10 & 3.11 (matrix) │
  │  [3] pip install requirements           │
  │  [4] pytest tests/ -v  ──► 16 tests    │
  │  [5] python src/train.py               │
  │       └─ Quality Gate:                  │
  │           R²   > 0.85  ✓               │
  │           MAE  < 5.0   ✓               │
  │           MAPE < 15%   ✓               │
  │  [6] Upload model artifacts             │
  └─────────────────────────────────────────┘
         │ (on main branch)
         ▼
  ┌─────────────────────────────────────────┐
  │  CD Workflow (cd.yml)                   │
  │                                         │
  │  [1] Run full test suite                │
  │  [2] Train model                        │
  │  [3] docker build ml-api:SHA            │
  │  [4] Push to registry (configurable)    │
  └─────────────────────────────────────────┘
```

---

## Project Structure

```
06_cicd-ml-pipeline/
├── .github/
│   └── workflows/
│       ├── ci.yml          ← Test + Quality Gate (every push)
│       └── cd.yml          ← Build + Deploy (main branch only)
├── src/
│   ├── data.py             ← Data generation & preprocessing
│   ├── model.py            ← EnergyPriceModel class
│   └── train.py            ← Training script with quality gate
├── tests/
│   └── test_model.py       ← 16 pytest unit tests
├── model_artifacts/        ← Saved model (auto-generated)
├── requirements.txt
└── README.md
```

---

## Test Suite (16 tests)

| Class | Tests |
|---|---|
| TestData | dataset shape, feature ranges, target positive, split ratio |
| TestModel | trains, predict shape, predict single, error handling, positivity, variance |
| TestMetrics | all metrics returned, R² acceptable, MAE reasonable |
| TestSerialization | save+load round-trip, loaded model is trained |

---

## Quality Gate

Training only succeeds if the model meets all thresholds:

| Metric | Threshold | Result |
|---|---|---|
| R² | > 0.85 | ✅ 0.937 |
| MAE | < 5.0 EUR/MWh | ✅ 1.72 |
| MAPE | < 15% | ✅ 4.0% |

---

## Run Locally

```bash
# Install
pip install -r requirements.txt

# Test
pytest tests/ -v

# Train (with quality gate)
python src/train.py
```

---

## Extensions

- Add **linting** with `flake8` / `ruff` as first CI step
- Add **coverage report** with `pytest-cov` and enforce > 80%
- Add **model drift detection** comparing new metrics to baseline
- Connect CD to **AWS ECS / Kubernetes** for container deployment
- Add **Slack notification** on pipeline failure
- Add **scheduled retraining** with `on: schedule` cron trigger
