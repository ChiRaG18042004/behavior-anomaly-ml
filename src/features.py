from __future__ import annotations

from pathlib import Path

import pandas as pd


FEATURE_COLUMNS = [
    "login_hour",
    "failed_logins",
    "data_download_mb",
    "files_touched",
    "external_emails",
    "new_device",
    "privilege_action",
    "travel_velocity_km",
]

TARGET_COLUMN = "is_anomaly"


def load_dataset(path: str | Path) -> tuple[pd.DataFrame, pd.Series]:
    frame = pd.read_csv(path)
    missing = [col for col in FEATURE_COLUMNS + [TARGET_COLUMN] if col not in frame.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    return frame[FEATURE_COLUMNS], frame[TARGET_COLUMN]
