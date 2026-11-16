from __future__ import annotations

import json
import sys

import joblib
import numpy as np
import pandas as pd

from live_ueba_engine import (
    COUNTRIES,
    DASHBOARD_DIR,
    MODEL_PATH,
    calculate_features,
    calibrate_model,
    connect,
    create_schema,
    empty_state,
    reset_live_store,
    set_metadata,
    update_state,
)


SIMULATION_START = pd.Timestamp("2026-06-01 08:00:00")


def seed_live_histories() -> int:
    """Give each user normal history so their first streamed event has a baseline."""
    np.random.seed(2026)
    sys.path.insert(0, str(DASHBOARD_DIR))
    from build_ueba_sim_dashboard_data import build_user_profiles

    profiles = build_user_profiles()
    records: list[tuple[str, str, str]] = []
    for _, profile_row in profiles.iterrows():
        profile = profile_row.to_dict()
        state = empty_state()
        timestamp = SIMULATION_START - pd.Timedelta(days=40)
        for _ in range(36):
            timestamp += pd.Timedelta(hours=float(np.random.uniform(10, 30)))
            is_weekend = timestamp.dayofweek >= 5
            country = profile["travel_country"] if np.random.random() < (profile["weekend_bias"] if is_weekend else profile["travel_prob"]) else profile["home_country"]
            event = {
                "timestamp": timestamp,
                "login_hour": int(np.clip(round(np.random.normal(profile["typical_login_hour"], profile["login_hour_std"])), 0, 23)),
                "data_volume_mb": round(max(1.0, np.random.normal(profile["typical_data_mb"], profile["data_mb_std"])), 2),
                "country": country,
            }
            calculate_features(event, state)
            update_state(event, state)
        # Align every saved baseline with the beginning of the live simulation.
        # Otherwise the first incoming event could have an artificial multi-day gap.
        state["last_timestamp"] = (
            SIMULATION_START - pd.Timedelta(hours=float(np.random.uniform(8, 24)))
        ).isoformat()
        records.append((profile["user_id"], json.dumps(profile), json.dumps(state)))

    with connect() as connection:
        connection.executemany(
            "INSERT INTO user_profiles(user_id, profile_json, state_json) VALUES (?, ?, ?)", records
        )
    return len(records)


def main() -> None:
    print("Training the offline UEBA model and calibrating its threshold from validation data...")
    artifact = calibrate_model()
    joblib.dump(artifact, MODEL_PATH)

    reset_live_store()
    create_schema()
    profile_count = seed_live_histories()
    set_metadata(
        {
            "model_status": "ready",
            "simulation_start": SIMULATION_START.isoformat(),
            "next_timestamp": SIMULATION_START.isoformat(),
            "next_event_number": 1,
            "pending_repeat_user": None,
            "threshold": artifact["threshold"],
            "training_rows": artifact["training_rows"],
            "validation_rows": artifact["validation_rows"],
            "validation_f1": artifact["validation_f1"],
            "validation_ensemble_precision": artifact["validation_ensemble_precision"],
            "validation_ensemble_recall": artifact["validation_ensemble_recall"],
            "contamination": 0.07,
            "note": "One event arrives per interval; event timestamps advance faster for demo purposes.",
        }
    )
    print(f"Ready: {profile_count} user baselines saved to {MODEL_PATH.parent}")
    print(f"Validation-chosen hybrid threshold: {artifact['threshold']:.4f}")
    print(
        "Validation-set ensemble (Isolation Forest AND LOF): "
        f"precision {artifact['validation_ensemble_precision']:.3f}, "
        f"recall {artifact['validation_ensemble_recall']:.3f}"
    )
    print("Next, start live_event_generator.py and then the Streamlit live dashboard.")


if __name__ == "__main__":
    main()