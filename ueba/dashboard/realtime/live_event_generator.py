from __future__ import annotations

import argparse
import time
from typing import Any

import numpy as np
import pandas as pd

from live_ueba_engine import (
    COUNTRIES,
    DB_PATH,
    calculate_features,
    get_metadata,
    load_artifact,
    load_profiles,
    save_event,
    score_event,
    set_metadata,
    update_state,
)


def build_event(profile: dict[str, Any], state: dict[str, Any], timestamp: pd.Timestamp, event_number: int, repeat: bool) -> dict[str, Any]:
    anomaly_type = "normal"
    is_anomaly = 0
    if repeat or np.random.random() < 0.12:
        anomaly_type = "rapid_repeat" if repeat else str(np.random.choice(["off_hours", "data_spike", "rapid_repeat", "new_country", "combo"]))
        is_anomaly = 1

    is_weekend = timestamp.dayofweek >= 5
    country = profile["travel_country"] if np.random.random() < (profile["weekend_bias"] if is_weekend else profile["travel_prob"]) else profile["home_country"]
    login_hour = int(np.clip(round(np.random.normal(profile["typical_login_hour"], profile["login_hour_std"])), 0, 23))
    volume = max(1.0, np.random.normal(profile["typical_data_mb"], profile["data_mb_std"]))

    if anomaly_type in ("off_hours", "combo"):
        login_hour = int(np.clip(round(profile["typical_login_hour"] + np.random.choice([-1, 1]) * np.random.uniform(3.2, 5.0)), 0, 23))
        timestamp = timestamp.normalize() + pd.Timedelta(hours=login_hour, minutes=np.random.randint(0, 60))
    if anomaly_type in ("data_spike", "combo"):
        volume = profile["typical_data_mb"] * np.random.uniform(2.0, 3.7)
    if anomaly_type in ("new_country", "combo"):
        unseen = [country_name for country_name in COUNTRIES if country_name not in state["countries"]]
        country = str(np.random.choice(unseen or [name for name in COUNTRIES if name != profile["home_country"]]))
    if anomaly_type == "rapid_repeat" and state["last_timestamp"]:
        timestamp = pd.Timestamp(state["last_timestamp"]) + pd.Timedelta(minutes=np.random.randint(5, 21))
        login_hour = timestamp.hour
        volume = profile["typical_data_mb"] * np.random.uniform(1.35, 2.1)

    return {
        "event_id": f"live_{event_number:07d}",
        "timestamp": timestamp.isoformat(),
        "user_id": profile["user_id"],
        "country": country,
        "login_hour": login_hour,
        "data_volume_mb": round(float(volume), 2),
        "event_type": anomaly_type,
        "is_anomaly": is_anomaly,
    }


def run(interval: float, count: int | None) -> None:
    if not DB_PATH.exists():
        raise FileNotFoundError("Run bootstrap_realtime_ueba.py once before starting the event generator.")
    np.random.seed(2027)
    artifact = load_artifact()
    sent = 0
    print("Live generator started. Press Ctrl+C to stop it.")
    while count is None or sent < count:
        metadata = get_metadata()
        profiles = load_profiles()
        if not profiles:
            raise RuntimeError("No user baselines found. Run bootstrap_realtime_ueba.py again.")
        repeat_user = metadata.get("pending_repeat_user")
        user_id = repeat_user or str(np.random.choice(list(profiles)))
        profile, state = profiles[user_id]
        timestamp = pd.Timestamp(metadata["next_timestamp"])
        event_number = int(metadata["next_event_number"])
        event = build_event(profile, state, timestamp, event_number, repeat=bool(repeat_user))
        features = calculate_features(event, state)
        scored = score_event(event, features, artifact)
        update_state(event, state)
        save_event(scored, state)

        next_repeat = user_id if event["event_type"] == "rapid_repeat" and not repeat_user else None
        set_metadata(
            {
                **metadata,
                "next_timestamp": (timestamp + pd.Timedelta(minutes=12)).isoformat(),
                "next_event_number": event_number + 1,
                "pending_repeat_user": next_repeat,
            }
        )
        decision = "ALERT" if scored["predicted_anomaly"] else "normal"
        print(f"{scored['event_id']} | {scored['user_id']} | {scored['event_type']} | risk {scored['risk_score']:05.2f} | {decision}")
        sent += 1
        if count is None or sent < count:
            time.sleep(interval)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate and score synthetic UEBA events in real time.")
    parser.add_argument("--interval", type=float, default=1.0, help="Seconds between arriving events (default: 1).")
    parser.add_argument("--count", type=int, default=None, help="Optional number of events, useful for a short test.")
    args = parser.parse_args()
    run(max(args.interval, 0.0), args.count)


if __name__ == "__main__":
    main()
