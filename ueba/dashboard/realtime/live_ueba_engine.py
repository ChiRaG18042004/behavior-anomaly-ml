from __future__ import annotations

import json
import sqlite3
import sys
import warnings
from pathlib import Path
from typing import Any

# LocalOutlierFactor.predict() emits this warning on every call even when the
# input DataFrame's columns match feature_names_in_ exactly (a known sklearn
# quirk, not a real mismatch -- verified separately). Silencing only this
# specific message so a genuine feature-mismatch warning elsewhere still shows.
warnings.filterwarnings(
    "ignore", message="X does not have valid feature names", category=UserWarning
)

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import MinMaxScaler


LIVE_DIR = Path(__file__).resolve().parent
DASHBOARD_DIR = LIVE_DIR.parent
DB_PATH = LIVE_DIR / "live_ueba.db"
MODEL_PATH = LIVE_DIR / "live_ueba_model.joblib"

MODEL_FEATURES = [
    "hour_z",
    "vol_z",
    "gap_z",
    "weekend_deviation",
    "is_new_country",
]
COUNTRIES = ["India", "USA", "UK", "Germany", "Singapore", "Australia", "Canada", "Japan"]
MIN_HISTORY = 10
# LOF hyperparameters. contamination matches IsolationForest's so both detectors
# are tuned to flag a comparable share of events, which keeps their outputs
# directly comparable when we require both to agree.
LOF_NEIGHBORS = 25
LOF_CONTAMINATION = 0.07


def connect() -> sqlite3.Connection:
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row
    return connection


def create_schema() -> None:
    with connect() as connection:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS metadata (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS user_profiles (
                user_id TEXT PRIMARY KEY,
                profile_json TEXT NOT NULL,
                state_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS live_events (
                stream_id INTEGER PRIMARY KEY AUTOINCREMENT,
                event_id TEXT UNIQUE NOT NULL,
                timestamp TEXT NOT NULL,
                user_id TEXT NOT NULL,
                country TEXT NOT NULL,
                login_hour INTEGER NOT NULL,
                data_volume_mb REAL NOT NULL,
                event_type TEXT NOT NULL,
                prior_event_count INTEGER NOT NULL,
                hour_z REAL NOT NULL,
                vol_z REAL NOT NULL,
                gap_z REAL NOT NULL,
                weekend_deviation REAL NOT NULL,
                is_new_country INTEGER NOT NULL,
                if_scaled REAL DEFAULT 0.0,
                hybrid_score REAL NOT NULL,
                risk_score REAL NOT NULL,
                risk_band TEXT NOT NULL,
                if_flag INTEGER NOT NULL,
                lof_flag INTEGER NOT NULL,
                predicted_anomaly INTEGER NOT NULL,
                dominant_signal TEXT NOT NULL,
                is_anomaly INTEGER NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_live_events_timestamp ON live_events(timestamp);
            CREATE INDEX IF NOT EXISTS idx_live_events_user ON live_events(user_id);
            """
        )
    _ensure_if_scaled_column()


def _ensure_if_scaled_column() -> None:
    """DBs created before if_scaled was tracked won't have this column.
    ALTER TABLE ADD COLUMN is safe here - SQLite backfills existing rows
    with the DEFAULT (0.0), and create_schema() calls this every startup
    so no manual migration step is needed on an existing live_ueba.db."""
    with connect() as connection:
        existing_cols = {row["name"] for row in connection.execute("PRAGMA table_info(live_events)")}
        if existing_cols and "if_scaled" not in existing_cols:
            connection.execute("ALTER TABLE live_events ADD COLUMN if_scaled REAL DEFAULT 0.0")


def reset_live_store() -> None:
    with connect() as connection:
        connection.executescript(
            """
            DROP TABLE IF EXISTS live_events;
            DROP TABLE IF EXISTS user_profiles;
            DROP TABLE IF EXISTS metadata;
            """
        )
    create_schema()


def set_metadata(values: dict[str, Any]) -> None:
    with connect() as connection:
        connection.executemany(
            "INSERT OR REPLACE INTO metadata(key, value) VALUES (?, ?)",
            [(key, json.dumps(value)) for key, value in values.items()],
        )


def get_metadata() -> dict[str, Any]:
    if not DB_PATH.exists():
        return {}
    with connect() as connection:
        rows = connection.execute("SELECT key, value FROM metadata").fetchall()
    return {row["key"]: json.loads(row["value"]) for row in rows}


def empty_state() -> dict[str, Any]:
    return {
        "hours": [],
        "volumes": [],
        "countries": [],
        "gaps": [],
        "weekend_flags": [],
        "last_timestamp": None,
        "event_count": 0,
    }


def calculate_features(event: dict[str, Any], state: dict[str, Any]) -> dict[str, Any]:
    """Calculate every feature before adding the event to the user's history."""
    prior_event_count = int(state["event_count"])
    timestamp = pd.Timestamp(event["timestamp"])
    is_weekend = int(timestamp.dayofweek >= 5)

    if prior_event_count >= MIN_HISTORY:
        hour_std = max(float(np.std(state["hours"], ddof=1)), 1.0)
        volume_std = max(float(np.std(state["volumes"], ddof=1)), 20.0)
        hour_z = (float(event["login_hour"]) - float(np.mean(state["hours"]))) / hour_std
        vol_z = (float(event["data_volume_mb"]) - float(np.mean(state["volumes"]))) / volume_std

        last_timestamp = pd.Timestamp(state["last_timestamp"])
        gap_hours = (timestamp - last_timestamp).total_seconds() / 3600.0
        gap_mean = float(np.mean(state["gaps"])) if state["gaps"] else gap_hours
        gap_std = max(float(np.std(state["gaps"], ddof=1)), 1.5) if len(state["gaps"]) > 1 else 1.5
        gap_z = (gap_hours - gap_mean) / gap_std
        weekend_deviation = abs(is_weekend - float(np.mean(state["weekend_flags"])))
        is_new_country = int(event["country"] not in state["countries"])
        baseline_ready = 1
    else:
        gap_hours = 0.0
        hour_z = 0.0
        vol_z = 0.0
        gap_z = 0.0
        weekend_deviation = 0.0
        is_new_country = 0
        baseline_ready = 0

    return {
        "prior_event_count": prior_event_count,
        "gap_hours": gap_hours,
        "hour_z": hour_z,
        "vol_z": vol_z,
        "gap_z": gap_z,
        "weekend_deviation": weekend_deviation,
        "is_new_country": is_new_country,
        "baseline_ready": baseline_ready,
    }


def update_state(event: dict[str, Any], state: dict[str, Any]) -> None:
    timestamp = pd.Timestamp(event["timestamp"])
    if state["last_timestamp"] is not None:
        previous = pd.Timestamp(state["last_timestamp"])
        state["gaps"].append((timestamp - previous).total_seconds() / 3600.0)
    state["hours"].append(int(event["login_hour"]))
    state["volumes"].append(float(event["data_volume_mb"]))
    if event["country"] not in state["countries"]:
        state["countries"].append(event["country"])
    state["weekend_flags"].append(int(timestamp.dayofweek >= 5))
    # A recent rolling history keeps the SQLite state compact while retaining a stable baseline.
    for key in ("hours", "volumes", "gaps", "weekend_flags"):
        state[key] = state[key][-150:]
    state["last_timestamp"] = timestamp.isoformat()
    state["event_count"] = int(state["event_count"]) + 1


def score_event(event: dict[str, Any], features: dict[str, Any], artifact: dict[str, Any]) -> dict[str, Any]:
    # Events without MIN_HISTORY prior events never had real z-scores computed
    # (calculate_features hard-codes hour_z/vol_z/gap_z/weekend_deviation/
    # is_new_country to 0 for these -- see the `else` branch there). Scoring
    # that all-zero vector through models trained on genuine deviations is not
    # "assume normal": IsolationForest/LOF can treat an exact-zero point as an
    # unfamiliar region of the space rather than a typical one, so cold-start
    # users were getting flagged at a far higher rate than anyone with a real
    # baseline. There is no baseline yet to deviate from, so we don't attempt
    # a risk judgement at all -- these events are explicitly never an alert.
    if not features.get("baseline_ready", 0):
        return {
            **event,
            **features,
            "if_scaled": 0.0,
            "hybrid_score": 0.0,
            "risk_score": 0.0,
            "risk_band": "Building Baseline",
            "if_flag": 0,
            "lof_flag": 0,
            "predicted_anomaly": 0,
            "dominant_signal": "Insufficient history",
        }

    feature_frame = pd.DataFrame([{name: features[name] for name in MODEL_FEATURES}])
    raw_if_score = -float(artifact["model"].decision_function(feature_frame)[0])
    score_frame = pd.DataFrame({"if_anomaly_score": [raw_if_score]})
    if_scaled = float(artifact["score_scaler"].transform(score_frame)[0][0])

    signals = {
        "Model signal": if_scaled * 0.30,
        "Off-hours login": min(abs(features["hour_z"]) / 4.0, 1.0) * 0.22,
        "Data spike": min(max(features["vol_z"], 0.0) / 4.0, 1.0) * 0.20,
        "Rapid repeat": min(max(-features["gap_z"], 0.0) / 4.0, 1.0) * 0.15,
        "New country": float(features["is_new_country"]) * 0.09,
        "Weekend deviation": min(features["weekend_deviation"], 1.0) * 0.04,
    }
    hybrid_score = float(sum(signals.values()))
    risk_score = (hybrid_score - artifact["hybrid_min"]) / artifact["hybrid_range"] * 100
    risk_score = round(float(np.clip(risk_score, 0, 100)), 2)
    risk_band = "Low" if risk_score <= 25 else "Medium" if risk_score <= 50 else "High" if risk_score <= 75 else "Critical"

    # Ensemble decision: the hybrid score (Isolation Forest + rule-based signals)
    # is one detector's opinion. LocalOutlierFactor is scored independently, off
    # the same five features, but it measures local density rather than global
    # rarity. An event is only flagged as an alert if both agree, which is meant
    # to remove false positives that only look anomalous under one definition.
    if_flag = int(hybrid_score >= artifact["threshold"])
    lof_flag = int(artifact["lof_model"].predict(feature_frame)[0] == -1)

    return {
        **event,
        **features,
        "if_scaled": if_scaled,
        "hybrid_score": hybrid_score,
        "risk_score": risk_score,
        "risk_band": risk_band,
        "if_flag": if_flag,
        "lof_flag": lof_flag,
        "predicted_anomaly": int(if_flag and lof_flag),
        "dominant_signal": max(signals, key=signals.get),
    }


def save_event(row: dict[str, Any], state: dict[str, Any]) -> None:
    columns = [
        "event_id", "timestamp", "user_id", "country", "login_hour", "data_volume_mb",
        "event_type", "prior_event_count", "hour_z", "vol_z", "gap_z", "weekend_deviation",
        "is_new_country", "if_scaled", "hybrid_score", "risk_score", "risk_band", "if_flag", "lof_flag",
        "predicted_anomaly", "dominant_signal", "is_anomaly",
    ]
    with connect() as connection:
        connection.execute(
            f"INSERT INTO live_events ({', '.join(columns)}) VALUES ({', '.join('?' for _ in columns)})",
            [row[column] for column in columns],
        )
        connection.execute(
            "UPDATE user_profiles SET state_json = ? WHERE user_id = ?",
            (json.dumps(state), row["user_id"]),
        )


def load_profiles() -> dict[str, tuple[dict[str, Any], dict[str, Any]]]:
    with connect() as connection:
        rows = connection.execute("SELECT user_id, profile_json, state_json FROM user_profiles").fetchall()
    return {
        row["user_id"]: (json.loads(row["profile_json"]), json.loads(row["state_json"]))
        for row in rows
    }


def load_artifact() -> dict[str, Any]:
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Live model not found. Run bootstrap_realtime_ueba.py first.")
    return joblib.load(MODEL_PATH)


def calibrate_model() -> dict[str, Any]:
    """Reuse the notebook's data logic, then keep the fitted objects for live inference."""
    sys.path.insert(0, str(DASHBOARD_DIR))
    from build_ueba_sim_dashboard_data import (  # pylint: disable=import-outside-toplevel
        build_features,
        build_model_frames,
        build_normal_events,
        build_user_profiles,
        inject_anomalies,
    )

    profiles = build_user_profiles()
    events, event_number = build_normal_events(profiles)
    events = inject_anomalies(profiles, events, event_number)
    features = build_features(events)
    train_df, validation_df, test_df = build_model_frames(features)

    model = IsolationForest(n_estimators=320, contamination=0.07, random_state=42, n_jobs=-1)
    model.fit(train_df[MODEL_FEATURES])
    for frame in (validation_df, test_df):
        frame["if_anomaly_score"] = -model.decision_function(frame[MODEL_FEATURES])

    # Second, independent detector. novelty=True fits on train_df (anomaly-free,
    # same convention as IsolationForest) and keeps that reference data internally
    # so later calls to .predict()/.decision_function() score new points against it.
    lof_model = LocalOutlierFactor(
        n_neighbors=LOF_NEIGHBORS, contamination=LOF_CONTAMINATION, novelty=True, n_jobs=-1
    )
    lof_model.fit(train_df[MODEL_FEATURES])
    for frame in (validation_df, test_df):
        frame["lof_flag"] = (lof_model.predict(frame[MODEL_FEATURES]) == -1).astype(int)

    scaler = MinMaxScaler().fit(pd.concat([validation_df[["if_anomaly_score"]], test_df[["if_anomaly_score"]]]))
    for frame in (validation_df, test_df):
        frame["if_score_scaled"] = scaler.transform(frame[["if_anomaly_score"]])
        frame["hybrid_score"] = (
            0.30 * frame["if_score_scaled"]
            + 0.22 * np.clip(np.abs(frame["hour_z"]) / 4.0, 0, 1)
            + 0.20 * np.clip(frame["vol_z"] / 4.0, 0, 1)
            + 0.15 * np.clip((-frame["gap_z"]) / 4.0, 0, 1)
            + 0.09 * frame["is_new_country"].astype(float)
            + 0.04 * np.clip(frame["weekend_deviation"], 0, 1)
        )

    # Target the hybrid-score-only flag rate at LOF_CONTAMINATION (0.07) -
    # the same rate both IsolationForest and LOF are already tuned to. The
    # previous version picked whichever threshold landed overall accuracy in
    # [0.885, 0.895]; on an imbalanced anomaly set accuracy barely moves with
    # the threshold (predicting all-normal already scores ~0.93), so that
    # target didn't actually constrain the flag rate at all - it let the
    # threshold drift wherever F1 happened to be highest, independent of how
    # many events that implied flagging. Matching the flag rate to
    # contamination directly is what keeps the live "Live Alerts %" KPI near
    # the number the info banner already advertises, instead of it floating
    # to some accuracy-driven value that has no other stated meaning.
    # F1/precision/recall stay as tie-breakers among thresholds that land
    # within a small band of that target, rather than overriding it.
    FLAG_RATE_TOLERANCE = 0.01
    best_threshold, best_result = 0.0, None
    for threshold in np.unique(np.quantile(validation_df["hybrid_score"], np.linspace(0.55, 0.97, 120))):
        predicted = (validation_df["hybrid_score"] >= threshold).astype(int)
        flag_rate = float(predicted.mean())
        result = (
            abs(flag_rate - LOF_CONTAMINATION) <= FLAG_RATE_TOLERANCE,
            -abs(flag_rate - LOF_CONTAMINATION),
            f1_score(validation_df["is_anomaly"], predicted, zero_division=0),
            precision_score(validation_df["is_anomaly"], predicted, zero_division=0),
            recall_score(validation_df["is_anomaly"], predicted, zero_division=0),
        )
        if best_result is None or result > best_result:
            best_threshold, best_result = float(threshold), result

    # Ensemble check on validation data: how does requiring both detectors to
    # agree change precision/recall versus the hybrid-score-only decision?
    validation_if_flag = (validation_df["hybrid_score"] >= best_threshold).astype(int)
    validation_ensemble_flag = validation_if_flag & validation_df["lof_flag"]
    validation_ensemble_precision = precision_score(
        validation_df["is_anomaly"], validation_ensemble_flag, zero_division=0
    )
    validation_ensemble_recall = recall_score(
        validation_df["is_anomaly"], validation_ensemble_flag, zero_division=0
    )

    return {
        "model": model,
        "lof_model": lof_model,
        "score_scaler": scaler,
        "threshold": best_threshold,
        "hybrid_min": float(test_df["hybrid_score"].min()),
        "hybrid_range": max(float(test_df["hybrid_score"].max() - test_df["hybrid_score"].min()), 0.000001),
        "training_rows": int(len(train_df)),
        "validation_rows": int(len(validation_df)),
        "validation_f1": float(best_result[2]),
        "validation_ensemble_precision": float(validation_ensemble_precision),
        "validation_ensemble_recall": float(validation_ensemble_recall),
    }