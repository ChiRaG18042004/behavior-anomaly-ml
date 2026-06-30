# Behavior Anomaly ML

Public-safe machine learning project for detecting unusual user behavior from synthetic enterprise activity logs.

This repo is designed to show an end-to-end ML workflow: data generation, feature engineering, model training, evaluation, and single-event prediction. It does not use private company data or confidential internship code.

## Why this project

Many security and trust systems need to identify unusual behavior without relying on one obvious rule. This project simulates user activity signals and trains a supervised model to classify events as normal or anomalous.

## What it demonstrates

- Synthetic dataset design for a security-style ML problem
- Feature engineering for behavioral risk signals
- Train/test split, preprocessing, and model evaluation
- Reproducible command-line workflow
- A prediction script that scores a new event

## Project structure

```text
behavior-anomaly-ml/
  src/
    generate_synthetic_logs.py
    features.py
    train_model.py
    predict.py
  tests/
    test_features.py
  data/
  models/
  requirements.txt
  README.md
```

## Quick start

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

python src/generate_synthetic_logs.py --rows 2500 --out data/synthetic_behavior_logs.csv
python src/train_model.py --data data/synthetic_behavior_logs.csv --model-out models/anomaly_model.joblib
python src/predict.py --model models/anomaly_model.joblib --sample examples/high_risk_event.json
```

## Example features

The synthetic logs include signals such as:

- Login hour
- Failed login count
- Download volume
- Files touched
- External email count
- New device indicator
- Privileged action indicator
- Impossible travel style signal

## Model

The training script uses a scikit-learn pipeline with scaling and a Random Forest classifier. Metrics are written to `models/metrics.json` after training.

## Recruiter note

This is a public portfolio version of a behavioral-risk ML problem. It is intentionally synthetic and does not contain proprietary data, private code, secrets, internal dashboards, or company-specific architecture.
