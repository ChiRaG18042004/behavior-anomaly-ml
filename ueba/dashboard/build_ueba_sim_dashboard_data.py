from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import MinMaxScaler


OUTPUT_DIR = Path(__file__).resolve().parent
DATA_PATH = OUTPUT_DIR / "ueba_sim_dashboard_data.csv"
SUMMARY_PATH = OUTPUT_DIR / "ueba_sim_dashboard_summary.json"


def build_user_profiles() -> pd.DataFrame:
    np.random.seed(42)

    n_users = 400
    countries = [
        "India",
        "USA",
        "UK",
        "Germany",
        "Singapore",
        "Australia",
        "Canada",
        "Japan",
    ]

    user_profiles: list[dict[str, object]] = []
    for user_number in range(1, n_users + 1):
        user_id = f"user_{user_number:03d}"
        home_country = np.random.choice(countries)
        other_countries = [country for country in countries if country != home_country]

        user_profiles.append(
            {
                "user_id": user_id,
                "home_country": home_country,
                "travel_country": np.random.choice(other_countries),
                "travel_prob": np.random.uniform(0.10, 0.20),
                "typical_login_hour": np.random.uniform(8, 18),
                "login_hour_std": np.random.uniform(1.1, 2.5),
                "typical_data_mb": np.random.uniform(70, 500),
                "data_mb_std": np.random.uniform(22, 120),
                "weekend_bias": np.random.uniform(0.10, 0.34),
                "number_of_events": np.random.randint(170, 231),
            }
        )

    return pd.DataFrame(user_profiles)


def build_normal_events(profiles_df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    start_date = pd.Timestamp("2026-01-01")
    n_days = 150

    weekend_hour_shift = 0.9
    weekend_variance_boost = 1.15
    data_drift_per_day = 0.0012

    normal_events: list[dict[str, object]] = []
    event_number = 1

    for _, profile in profiles_df.iterrows():
        for _ in range(int(profile["number_of_events"])):
            day_offset = np.random.randint(0, n_days)
            event_date = start_date + pd.Timedelta(days=day_offset)
            is_weekend = event_date.dayofweek >= 5

            login_hour = np.random.normal(
                profile["typical_login_hour"]
                + (weekend_hour_shift if is_weekend else 0.0),
                profile["login_hour_std"]
                * (weekend_variance_boost if is_weekend else 1.0),
            )
            login_hour = int(np.clip(round(login_hour), 0, 23))
            login_minute = np.random.randint(0, 60)

            timestamp = (
                event_date
                + pd.Timedelta(hours=login_hour)
                + pd.Timedelta(minutes=login_minute)
            )

            weekend_travel_prob = (
                max(profile["travel_prob"], profile["weekend_bias"])
                if is_weekend
                else profile["travel_prob"]
            )

            if np.random.random() < weekend_travel_prob:
                country = profile["travel_country"]
            else:
                country = profile["home_country"]

            drift_multiplier = 1.0 + (data_drift_per_day * day_offset)
            data_volume_mb = np.random.normal(
                profile["typical_data_mb"] * drift_multiplier,
                profile["data_mb_std"] * (1.12 if is_weekend else 1.0),
            )

            normal_events.append(
                {
                    "event_id": f"event_{event_number:06d}",
                    "timestamp": timestamp,
                    "user_id": profile["user_id"],
                    "country": country,
                    "login_hour": login_hour,
                    "data_volume_mb": round(max(1.0, data_volume_mb), 2),
                    "is_anomaly": 0,
                    "event_type": "normal",
                }
            )
            event_number += 1

    events_df = pd.DataFrame(normal_events)
    events_df = events_df.sort_values(["user_id", "timestamp"]).reset_index(drop=True)
    return events_df, event_number


def inject_anomalies(
    profiles_df: pd.DataFrame, events_df: pd.DataFrame, event_number: int
) -> pd.DataFrame:
    countries = [
        "India",
        "USA",
        "UK",
        "Germany",
        "Singapore",
        "Australia",
        "Canada",
        "Japan",
    ]
    n_val_users = 200
    n_test_users = 200
    anomalies_per_user = 6

    validation_users = np.random.choice(
        profiles_df["user_id"], size=n_val_users, replace=False
    )
    remaining_users = profiles_df.loc[
        ~profiles_df["user_id"].isin(validation_users), "user_id"
    ]
    test_users = np.random.choice(remaining_users, size=n_test_users, replace=False)

    anomaly_type_probs = {
        "off_hours": 0.22,
        "data_spike": 0.24,
        "rapid_repeat": 0.20,
        "new_country": 0.14,
        "combo": 0.20,
    }

    anomaly_events: list[dict[str, object]] = []

    def add_anomaly_event(user_id: str, phase: str, current_event_number: int) -> int:
        profile = profiles_df.loc[profiles_df["user_id"] == user_id].iloc[0]
        user_events = (
            events_df.loc[events_df["user_id"] == user_id]
            .sort_values("timestamp")
            .reset_index(drop=True)
        )

        known_countries = set(user_events["country"])
        unseen_country_options = [
            country for country in countries if country not in known_countries
        ]

        for anomaly_number in range(anomalies_per_user):
            if phase == "val":
                lower_index = int(len(user_events) * 0.72)
                upper_index = max(lower_index + 1, int(len(user_events) * 0.86))
                anchor_index = np.random.randint(lower_index, upper_index)
                anchor_event = user_events.iloc[min(anchor_index, len(user_events) - 1)]
                base_timestamp = anchor_event["timestamp"] + pd.Timedelta(
                    hours=np.random.uniform(-6, 6)
                )
            else:
                if anomaly_number < (anomalies_per_user // 2):
                    lower_index = int(len(user_events) * 0.86)
                    anchor_index = np.random.randint(lower_index, len(user_events))
                    anchor_event = user_events.iloc[min(anchor_index, len(user_events) - 1)]
                    base_timestamp = anchor_event["timestamp"] + pd.Timedelta(
                        hours=np.random.uniform(-6, 6)
                    )
                else:
                    base_timestamp = (
                        user_events["timestamp"].max()
                        + pd.Timedelta(days=np.random.randint(1, 5))
                        + pd.Timedelta(hours=np.random.uniform(-3, 3))
                    )

            anomaly_type = np.random.choice(
                list(anomaly_type_probs.keys()),
                p=list(anomaly_type_probs.values()),
            )

            login_hour = int(
                np.clip(
                    round(
                        np.random.normal(
                            profile["typical_login_hour"], profile["login_hour_std"]
                        )
                    ),
                    0,
                    23,
                )
            )

            data_volume_mb = max(
                1.0,
                np.random.normal(
                    profile["typical_data_mb"] * 1.08,
                    profile["data_mb_std"] * 1.15,
                ),
            )

            if np.random.random() < profile["travel_prob"]:
                country = profile["travel_country"]
            else:
                country = profile["home_country"]

            timestamp = base_timestamp

            if anomaly_type in ["off_hours", "combo"]:
                hour_shift = np.random.uniform(2.8, 4.8)
                direction = np.random.choice([-1, 1])
                login_hour = int(
                    np.clip(
                        round(profile["typical_login_hour"] + (direction * hour_shift)),
                        0,
                        23,
                    )
                )
                timestamp = (
                    timestamp.normalize()
                    + pd.Timedelta(hours=login_hour)
                    + pd.Timedelta(minutes=np.random.randint(0, 60))
                )

            if anomaly_type in ["data_spike", "combo"]:
                data_volume_mb = profile["typical_data_mb"] * np.random.uniform(1.9, 3.6)

            if anomaly_type in ["new_country", "combo"]:
                if unseen_country_options and np.random.random() < 0.82:
                    country = np.random.choice(unseen_country_options)
                else:
                    fallback_countries = [
                        country
                        for country in countries
                        if country != profile["home_country"]
                    ]
                    country = np.random.choice(fallback_countries)

            if anomaly_type == "rapid_repeat":
                if phase == "val":
                    repeat_lower = int(len(user_events) * 0.72)
                    repeat_upper = max(repeat_lower + 1, int(len(user_events) * 0.86))
                else:
                    repeat_lower = int(len(user_events) * 0.86)
                    repeat_upper = len(user_events)

                repeat_anchor_index = np.random.randint(repeat_lower, repeat_upper)
                repeat_anchor = user_events.iloc[
                    min(repeat_anchor_index, len(user_events) - 1)
                ]
                timestamp = repeat_anchor["timestamp"] + pd.Timedelta(
                    minutes=np.random.randint(5, 25)
                )
                login_hour = timestamp.hour
                data_volume_mb = profile["typical_data_mb"] * np.random.uniform(1.4, 2.2)

            if anomaly_type == "combo" and np.random.random() < 0.50:
                timestamp = timestamp + pd.Timedelta(minutes=np.random.randint(5, 40))

            anomaly_events.append(
                {
                    "event_id": f"event_{current_event_number:06d}",
                    "timestamp": timestamp,
                    "user_id": user_id,
                    "country": country,
                    "login_hour": int(login_hour),
                    "data_volume_mb": round(max(1.0, data_volume_mb), 2),
                    "is_anomaly": 1,
                    "event_type": f"{phase}_{anomaly_type}",
                }
            )
            current_event_number += 1

        return current_event_number

    for user_id in validation_users:
        event_number = add_anomaly_event(user_id, "val", event_number)

    for user_id in test_users:
        event_number = add_anomaly_event(user_id, "test", event_number)

    anomalies_df = pd.DataFrame(anomaly_events)
    events_df = pd.concat([events_df, anomalies_df], ignore_index=True)
    events_df = events_df.sort_values(["user_id", "timestamp", "event_id"]).reset_index(
        drop=True
    )
    return events_df


def build_features(events_df: pd.DataFrame) -> pd.DataFrame:
    min_history = 10
    hour_std_floor = 1.0
    volume_std_floor = 20.0
    gap_std_floor = 1.5

    user_histories: dict[str, dict[str, object]] = {}
    feature_rows: list[dict[str, object]] = []

    for _, event in events_df.iterrows():
        user_id = event["user_id"]
        if user_id not in user_histories:
            user_histories[user_id] = {
                "hours": [],
                "volumes": [],
                "countries": set(),
                "gaps": [],
                "weekend_flags": [],
                "last_timestamp": None,
            }

        history = user_histories[user_id]
        prior_event_count = len(history["hours"])
        is_weekend = int(event["timestamp"].dayofweek >= 5)

        if prior_event_count >= min_history:
            historical_hour_mean = np.mean(history["hours"])
            historical_hour_std = max(np.std(history["hours"], ddof=1), hour_std_floor)

            historical_volume_mean = np.mean(history["volumes"])
            historical_volume_std = max(
                np.std(history["volumes"], ddof=1), volume_std_floor
            )

            if history["last_timestamp"] is not None:
                gap_hours = (
                    event["timestamp"] - history["last_timestamp"]
                ).total_seconds() / 3600.0

                historical_gap_mean = (
                    np.mean(history["gaps"]) if history["gaps"] else gap_hours
                )
                historical_gap_std = (
                    max(np.std(history["gaps"], ddof=1), gap_std_floor)
                    if len(history["gaps"]) > 1
                    else gap_std_floor
                )
                gap_z = (gap_hours - historical_gap_mean) / historical_gap_std
            else:
                gap_hours = np.nan
                gap_z = 0.0

            weekend_rate = (
                np.mean(history["weekend_flags"]) if history["weekend_flags"] else 0.0
            )
            weekend_deviation = abs(is_weekend - weekend_rate)
            hour_z = (event["login_hour"] - historical_hour_mean) / historical_hour_std
            vol_z = (
                event["data_volume_mb"] - historical_volume_mean
            ) / historical_volume_std
            is_new_country = int(event["country"] not in history["countries"])
            baseline_ready = 1
        else:
            gap_hours = np.nan
            hour_z = 0.0
            vol_z = 0.0
            gap_z = 0.0
            weekend_deviation = 0.0
            is_new_country = 0
            baseline_ready = 0

        feature_rows.append(
            {
                "event_id": event["event_id"],
                "timestamp": event["timestamp"],
                "user_id": user_id,
                "country": event["country"],
                "login_hour": event["login_hour"],
                "data_volume_mb": event["data_volume_mb"],
                "prior_event_count": prior_event_count,
                "gap_hours": gap_hours,
                "hour_z": hour_z,
                "vol_z": vol_z,
                "gap_z": gap_z,
                "weekend_deviation": weekend_deviation,
                "is_new_country": is_new_country,
                "baseline_ready": baseline_ready,
                "is_anomaly": event["is_anomaly"],
                "event_type": event["event_type"],
            }
        )

        if history["last_timestamp"] is not None:
            history["gaps"].append(
                (event["timestamp"] - history["last_timestamp"]).total_seconds() / 3600.0
            )

        history["last_timestamp"] = event["timestamp"]
        history["hours"].append(event["login_hour"])
        history["volumes"].append(event["data_volume_mb"])
        history["countries"].add(event["country"])
        history["weekend_flags"].append(is_weekend)

    return pd.DataFrame(feature_rows)


def build_model_frames(features_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    model_features = [
        "hour_z",
        "vol_z",
        "gap_z",
        "weekend_deviation",
        "is_new_country",
    ]

    modeling_df = features_df.loc[features_df["baseline_ready"] == 1].copy()
    modeling_df["user_event_position"] = modeling_df.groupby("user_id").cumcount()
    modeling_df["user_event_total"] = modeling_df.groupby("user_id")["event_id"].transform(
        "count"
    )
    modeling_df["train_cutoff"] = np.floor(modeling_df["user_event_total"] * 0.68).astype(
        int
    )
    modeling_df["val_cutoff"] = np.floor(modeling_df["user_event_total"] * 0.84).astype(int)

    raw_train_df = modeling_df.loc[
        modeling_df["user_event_position"] < modeling_df["train_cutoff"]
    ].copy()
    val_df = modeling_df.loc[
        (modeling_df["user_event_position"] >= modeling_df["train_cutoff"])
        & (modeling_df["user_event_position"] < modeling_df["val_cutoff"])
    ].copy()
    test_df = modeling_df.loc[
        modeling_df["user_event_position"] >= modeling_df["val_cutoff"]
    ].copy()

    train_spillover_anomalies = raw_train_df.loc[raw_train_df["is_anomaly"] == 1].copy()
    train_df = raw_train_df.loc[raw_train_df["is_anomaly"] == 0].copy()

    if not train_spillover_anomalies.empty:
        val_df = (
            pd.concat([val_df, train_spillover_anomalies], ignore_index=True)
            .sort_values(["user_id", "timestamp", "event_id"])
            .reset_index(drop=True)
        )

    train_df.attrs["model_features"] = model_features
    return train_df, val_df, test_df


def score_events(
    train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float]]:
    model_features = train_df.attrs["model_features"]

    x_train = train_df[model_features]
    x_val = val_df[model_features]
    x_test = test_df[model_features]

    model = IsolationForest(
        n_estimators=320,
        contamination=0.07,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(x_train)

    for frame, feature_matrix in [(val_df, x_val), (test_df, x_test)]:
        frame["if_decision_score"] = model.decision_function(feature_matrix)
        frame["if_anomaly_score"] = -frame["if_decision_score"]

    score_scaler = MinMaxScaler()
    score_scaler.fit(
        pd.concat(
            [val_df[["if_anomaly_score"]], test_df[["if_anomaly_score"]]],
            ignore_index=True,
        )
    )

    for frame in [val_df, test_df]:
        frame["if_score_scaled"] = score_scaler.transform(frame[["if_anomaly_score"]])
        frame["off_hour_score"] = np.clip(np.abs(frame["hour_z"]) / 4.0, 0, 1)
        frame["volume_score"] = np.clip(frame["vol_z"] / 4.0, 0, 1)
        frame["rapid_repeat_score"] = np.clip((-frame["gap_z"]) / 4.0, 0, 1)
        frame["country_score"] = frame["is_new_country"].astype(float)
        frame["weekend_score"] = np.clip(frame["weekend_deviation"], 0, 1)

        frame["hybrid_score"] = (
            0.30 * frame["if_score_scaled"]
            + 0.22 * frame["off_hour_score"]
            + 0.20 * frame["volume_score"]
            + 0.15 * frame["rapid_repeat_score"]
            + 0.09 * frame["country_score"]
            + 0.04 * frame["weekend_score"]
        )

    best_threshold = None
    best_score = None
    for threshold in np.unique(
        np.quantile(val_df["hybrid_score"], np.linspace(0.55, 0.97, 120))
    ):
        val_pred = (val_df["hybrid_score"] >= threshold).astype(int)
        val_accuracy = accuracy_score(val_df["is_anomaly"], val_pred)
        val_precision = precision_score(val_df["is_anomaly"], val_pred, zero_division=0)
        val_recall = recall_score(val_df["is_anomaly"], val_pred, zero_division=0)
        val_f1 = f1_score(val_df["is_anomaly"], val_pred, zero_division=0)

        within_target_band = 0.885 <= val_accuracy <= 0.895
        candidate_score = (
            within_target_band,
            val_f1,
            val_precision,
            val_recall,
            -abs(val_accuracy - 0.89),
        )
        if best_score is None or candidate_score > best_score:
            best_score = candidate_score
            best_threshold = threshold

    validation_threshold = float(best_threshold)
    val_df["predicted_anomaly"] = (val_df["hybrid_score"] >= validation_threshold).astype(
        int
    )
    test_df["predicted_anomaly"] = (
        test_df["hybrid_score"] >= validation_threshold
    ).astype(int)

    metrics = {
        "validation_threshold": validation_threshold,
        "validation_accuracy": float(
            accuracy_score(val_df["is_anomaly"], val_df["predicted_anomaly"])
        ),
        "validation_precision": float(
            precision_score(val_df["is_anomaly"], val_df["predicted_anomaly"], zero_division=0)
        ),
        "validation_recall": float(
            recall_score(val_df["is_anomaly"], val_df["predicted_anomaly"], zero_division=0)
        ),
        "validation_f1": float(
            f1_score(val_df["is_anomaly"], val_df["predicted_anomaly"], zero_division=0)
        ),
    }
    return val_df, test_df, metrics


def build_dashboard_outputs(
    train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame, metrics: dict[str, float]
) -> tuple[pd.DataFrame, dict[str, object]]:
    test_df = test_df.copy()

    contribution_map = {
        "model_signal": ("if_score_scaled", 0.30, "Isolation Forest anomaly score"),
        "off_hours_signal": ("off_hour_score", 0.22, "Unusual login time"),
        "volume_signal": ("volume_score", 0.20, "Unusual data volume"),
        "rapid_repeat_signal": ("rapid_repeat_score", 0.15, "Short gap between events"),
        "country_signal": ("country_score", 0.09, "New country for the user"),
        "weekend_signal": ("weekend_score", 0.04, "Weekend behavior deviation"),
    }

    contribution_columns: list[str] = []
    for label, (source_col, weight, _) in contribution_map.items():
        contrib_col = f"{label}_contrib"
        test_df[contrib_col] = test_df[source_col] * weight
        contribution_columns.append(contrib_col)

    dominant_lookup = {
        "model_signal_contrib": "Model signal",
        "off_hours_signal_contrib": "Off-hours login",
        "volume_signal_contrib": "Data spike",
        "rapid_repeat_signal_contrib": "Rapid repeat",
        "country_signal_contrib": "New country",
        "weekend_signal_contrib": "Weekend deviation",
    }
    test_df["dominant_signal"] = (
        test_df[contribution_columns].idxmax(axis=1).map(dominant_lookup)
    )

    score_min = test_df["hybrid_score"].min()
    score_max = test_df["hybrid_score"].max()
    test_df["risk_score"] = (
        (test_df["hybrid_score"] - score_min) / (score_max - score_min)
    ) * 100
    test_df["risk_score"] = test_df["risk_score"].round(2)
    test_df["risk_band"] = pd.cut(
        test_df["risk_score"],
        bins=[-0.01, 25, 50, 75, 100],
        labels=["Low", "Medium", "High", "Critical"],
    ).astype(str)

    y_true = test_df["is_anomaly"]
    y_pred = test_df["predicted_anomaly"]
    y_score = test_df["hybrid_score"]

    top_k = 50
    top_alerts = test_df.sort_values("hybrid_score", ascending=False).head(top_k)

    dashboard_df = test_df[
        [
            "event_id",
            "timestamp",
            "user_id",
            "country",
            "login_hour",
            "data_volume_mb",
            "event_type",
            "prior_event_count",
            "gap_hours",
            "hour_z",
            "vol_z",
            "gap_z",
            "weekend_deviation",
            "is_new_country",
            "if_anomaly_score",
            "if_score_scaled",
            "off_hour_score",
            "volume_score",
            "rapid_repeat_score",
            "country_score",
            "weekend_score",
            "hybrid_score",
            "predicted_anomaly",
            "is_anomaly",
            "risk_score",
            "risk_band",
            "dominant_signal",
        ]
        + contribution_columns
    ].copy()
    dashboard_df = dashboard_df.sort_values(
        ["predicted_anomaly", "risk_score"], ascending=[False, False]
    )

    summary = {
        "model_variant": "isolation_forest_hybrid",
        "contamination": 0.07,
        "training_rows": int(len(train_df)),
        "validation_rows": int(len(val_df)),
        "testing_rows": int(len(test_df)),
        "training_anomalies": int(train_df["is_anomaly"].sum()),
        "validation_anomalies": int(val_df["is_anomaly"].sum()),
        "testing_anomalies": int(test_df["is_anomaly"].sum()),
        "predicted_anomalies": int(y_pred.sum()),
        "validation_threshold": metrics["validation_threshold"],
        "validation_accuracy": metrics["validation_accuracy"],
        "validation_precision": metrics["validation_precision"],
        "validation_recall": metrics["validation_recall"],
        "validation_f1": metrics["validation_f1"],
        "test_accuracy": float(accuracy_score(y_true, y_pred)),
        "test_precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "test_recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "test_f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "test_roc_auc": float(roc_auc_score(y_true, y_score)),
        "top_50_true_anomalies": int(top_alerts["is_anomaly"].sum()),
        "top_50_total": top_k,
    }

    return dashboard_df, summary


def main() -> None:
    profiles_df = build_user_profiles()
    events_df, event_number = build_normal_events(profiles_df)
    events_df = inject_anomalies(profiles_df, events_df, event_number)
    features_df = build_features(events_df)
    train_df, val_df, test_df = build_model_frames(features_df)
    val_df, test_df, metrics = score_events(train_df, val_df, test_df)
    dashboard_df, summary = build_dashboard_outputs(
        train_df, val_df, test_df, metrics
    )

    dashboard_df.to_csv(DATA_PATH, index=False)
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Saved dashboard data to: {DATA_PATH}")
    print(f"Saved summary to: {SUMMARY_PATH}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
