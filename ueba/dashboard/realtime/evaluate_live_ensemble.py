from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pandas as pd
from sklearn.metrics import precision_score, recall_score

from live_ueba_engine import DB_PATH


LIVE_STREAM_BASELINE = {
    # Recorded before the LOF ensemble was added, from the single-detector
    # (hybrid-score-only) live stream. Kept here so every run of this script
    # shows the before/after comparison without needing the old DB around.
    "precision": 0.372,
    "recall": 0.889,
}


def load_events() -> pd.DataFrame:
    if not DB_PATH.exists():
        raise FileNotFoundError("live_ueba.db not found. Run bootstrap_realtime_ueba.py first.")
    with sqlite3.connect(DB_PATH) as connection:
        df = pd.read_sql_query("SELECT * FROM live_events", connection)
    if df.empty:
        raise RuntimeError("No events in live_ueba.db yet. Run live_event_generator.py first.")
    if "if_flag" not in df.columns or "lof_flag" not in df.columns:
        raise RuntimeError(
            "This database was created before the LOF ensemble was added. "
            "Re-run bootstrap_realtime_ueba.py to reset it with the new schema, "
            "then re-run live_event_generator.py to collect fresh events."
        )
    return df


def evaluate(df: pd.DataFrame) -> dict:
    y_true = df["is_anomaly"]

    if_only_precision = precision_score(y_true, df["if_flag"], zero_division=0)
    if_only_recall = recall_score(y_true, df["if_flag"], zero_division=0)

    ensemble_precision = precision_score(y_true, df["predicted_anomaly"], zero_division=0)
    ensemble_recall = recall_score(y_true, df["predicted_anomaly"], zero_division=0)

    # Events IF alone would have flagged, but LOF disagreed with -- these are
    # the false positives the ensemble is designed to filter out. Split by
    # whether they were true or false positives to see what got traded away.
    if_only_alerts = df[df["if_flag"] == 1]
    overruled = if_only_alerts[if_only_alerts["lof_flag"] == 0]
    overruled_false_positives = int((overruled["is_anomaly"] == 0).sum())
    overruled_true_positives = int((overruled["is_anomaly"] == 1).sum())

    return {
        "events_evaluated": int(len(df)),
        "total_anomalies": int(y_true.sum()),
        "if_only": {"precision": round(float(if_only_precision), 3), "recall": round(float(if_only_recall), 3)},
        "ensemble": {"precision": round(float(ensemble_precision), 3), "recall": round(float(ensemble_recall), 3)},
        "recorded_single_detector_baseline": LIVE_STREAM_BASELINE,
        "lof_overruled_if_alerts": {
            "total": int(len(overruled)),
            "were_false_positives": overruled_false_positives,
            "were_true_positives": overruled_true_positives,
        },
    }


def main() -> None:
    df = load_events()
    results = evaluate(df)

    print(f"Evaluated {results['events_evaluated']} live events "
          f"({results['total_anomalies']} true anomalies)\n")

    print("Recorded single-detector baseline (earlier live run):")
    print(f"  precision {LIVE_STREAM_BASELINE['precision']:.3f}, recall {LIVE_STREAM_BASELINE['recall']:.3f}\n")

    print("IF-only, measured on this run's data (for an apples-to-apples check):")
    print(f"  precision {results['if_only']['precision']:.3f}, recall {results['if_only']['recall']:.3f}\n")

    print("Ensemble (Isolation Forest AND LOF):")
    print(f"  precision {results['ensemble']['precision']:.3f}, recall {results['ensemble']['recall']:.3f}\n")

    overruled = results["lof_overruled_if_alerts"]
    print(f"LOF overruled {overruled['total']} of IF's alerts "
          f"({overruled['were_false_positives']} were false positives, "
          f"{overruled['were_true_positives']} were true positives that got missed).")

    output_path = Path(__file__).resolve().parent / "ensemble_evaluation_result.json"
    output_path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved full results to {output_path.name}")


if __name__ == "__main__":
    main()