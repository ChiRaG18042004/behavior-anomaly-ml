from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from features import FEATURE_COLUMNS


def predict(model_path: Path, sample_path: Path) -> dict:
    model = joblib.load(model_path)
    sample = json.loads(sample_path.read_text(encoding="utf-8"))
    frame = pd.DataFrame([{col: sample[col] for col in FEATURE_COLUMNS}])
    probability = float(model.predict_proba(frame)[0, 1])
    return {
        "anomaly_probability": round(probability, 4),
        "predicted_label": int(probability >= 0.5),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--sample", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(predict(args.model, args.sample), indent=2))


if __name__ == "__main__":
    main()
