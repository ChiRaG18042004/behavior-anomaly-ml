from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_curve, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from features import load_dataset


def train(data_path: Path, model_out: Path) -> dict:
    x, y = load_dataset(data_path)
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.25, random_state=42, stratify=y
    )

    model = Pipeline(
        steps=[
            ("scale", StandardScaler()),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=160,
                    max_depth=8,
                    random_state=42,
                    class_weight="balanced",
                ),
            ),
        ]
    )
    model.fit(x_train, y_train)

    probabilities = model.predict_proba(x_test)[:, 1]
    precision, recall, thresholds = precision_recall_curve(y_test, probabilities)
    f1_scores = (2 * precision * recall) / np.maximum(precision + recall, 1e-9)
    best_index = int(np.argmax(f1_scores[:-1]))
    threshold = float(thresholds[best_index])
    predictions = (probabilities >= threshold).astype(int)
    metrics = {
        "roc_auc": round(float(roc_auc_score(y_test, probabilities)), 4),
        "decision_threshold": round(threshold, 4),
        "confusion_matrix": confusion_matrix(y_test, predictions).tolist(),
        "classification_report": classification_report(y_test, predictions, output_dict=True),
    }

    model_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_out)
    (model_out.parent / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/synthetic_behavior_logs.csv"))
    parser.add_argument("--model-out", type=Path, default=Path("models/anomaly_model.joblib"))
    args = parser.parse_args()

    metrics = train(args.data, args.model_out)
    print(json.dumps({"roc_auc": metrics["roc_auc"], "model": str(args.model_out)}, indent=2))


if __name__ == "__main__":
    main()
