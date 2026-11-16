from __future__ import annotations

import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


DEFAULT_DATA_ROOT = Path(r"C:\Users\Asus\Desktop\UEBA\data\cert_r4_2")
OUTPUT_DIR = Path(__file__).resolve().parent
LOGON_PATH = DEFAULT_DATA_ROOT / "r4.2" / "logon.csv"
DEVICE_PATH = DEFAULT_DATA_ROOT / "r4.2" / "device.csv"
HTTP_PATH = DEFAULT_DATA_ROOT / "r4.2" / "http.csv"
FILE_PATH = DEFAULT_DATA_ROOT / "r4.2" / "file.csv"
ANSWERS_DIR = DEFAULT_DATA_ROOT / "answers"
DOMAIN_RE = re.compile(r"https?://([^/]+)")


def load_malicious_ids(answers_dir: Path) -> set[str]:
    malicious_ids: set[str] = set()
    for folder in sorted(answers_dir.iterdir()):
        if not folder.is_dir():
            continue
        for csv_path in sorted(folder.glob("*.csv")):
            with csv_path.open("r", encoding="utf-8", errors="ignore", newline="") as handle:
                reader = csv.reader(handle)
                for row in reader:
                    if len(row) >= 2:
                        malicious_ids.add(row[1])
    return malicious_ids


def build_is_new_pc(logon_df: pd.DataFrame) -> pd.Series:
    seen_pairs: set[tuple[str, str]] = set()
    values: list[int] = []
    for user, pc in zip(logon_df["user"], logon_df["pc"]):
        pair = (user, pc)
        if pair in seen_pairs:
            values.append(0)
        else:
            values.append(1)
            seen_pairs.add(pair)
    return pd.Series(values, index=logon_df.index, dtype="int8")


def compute_hour_z(df: pd.DataFrame, stats: pd.DataFrame) -> pd.Series:
    mean_lookup = stats.set_index("user")["mean"]
    std_lookup = stats.set_index("user")["std"]
    z = (df["hour"] - df["user"].map(mean_lookup)) / df["user"].map(std_lookup)
    return z.astype("float64").fillna(0.0)


def extract_domain(url: object) -> str | None:
    match = DOMAIN_RE.match(str(url))
    return match.group(1).lower() if match else None


def build_sessions(logon_df: pd.DataFrame) -> pd.DataFrame:
    logon_df_sorted = logon_df.sort_values(["user", "pc", "date"]).reset_index(drop=True)
    logon_df_sorted["prev_activity"] = logon_df_sorted.groupby(["user", "pc"])["activity"].shift(1)
    is_redundant_logon = (
        (logon_df_sorted["activity"] == "Logon")
        & (logon_df_sorted["prev_activity"] == "Logon")
    )

    logon_events = logon_df_sorted[
        (logon_df_sorted["activity"] == "Logon") & (~is_redundant_logon)
    ].copy()
    logoff_events = logon_df_sorted[logon_df_sorted["activity"] == "Logoff"].copy()

    logon_events = logon_events.sort_values("date").reset_index(drop=True)
    logoff_events = logoff_events.sort_values("date").reset_index(drop=True)
    logon_events["session_id"] = logon_events.index

    sessions = pd.merge_asof(
        logon_events[["session_id", "user", "pc", "date"]],
        logoff_events[["user", "pc", "date"]].rename(columns={"date": "logoff_time"}),
        left_on="date",
        right_on="logoff_time",
        by=["user", "pc"],
        direction="forward",
    ).rename(columns={"date": "logon_time"})

    max_hours = 16
    too_long_or_missing = sessions["logoff_time"].isna() | (
        (sessions["logoff_time"] - sessions["logon_time"]) > pd.Timedelta(hours=max_hours)
    )
    sessions["session_end"] = sessions["logoff_time"]
    sessions.loc[too_long_or_missing, "session_end"] = (
        sessions.loc[too_long_or_missing, "logon_time"] + pd.Timedelta(hours=max_hours)
    )
    return sessions


def build_session_http_features(sessions_sorted: pd.DataFrame) -> pd.DataFrame:
    session_http_stats: dict[int, dict[str, object]] = defaultdict(
        lambda: {
            "http_count": 0,
            "distinct_domains": set(),
            "http_after_hours_count": 0,
            "wikileaks_flag": 0,
        }
    )

    chunk_iter = pd.read_csv(
        HTTP_PATH,
        usecols=["date", "user", "pc", "url"],
        chunksize=500_000,
        parse_dates=["date"],
    )

    total_matched = 0
    total_unmatched = 0
    for chunk_number, chunk in enumerate(chunk_iter, start=1):
        chunk = chunk.sort_values("date").reset_index(drop=True)
        matched = pd.merge_asof(
            chunk,
            sessions_sorted[["session_id", "user", "pc", "logon_time", "session_end"]],
            left_on="date",
            right_on="logon_time",
            by=["user", "pc"],
            direction="backward",
        )
        is_within_session = matched["date"] <= matched["session_end"]
        total_matched += int(is_within_session.sum())
        total_unmatched += int((~is_within_session).sum())

        valid = matched[is_within_session].copy()
        valid["hour"] = valid["date"].dt.hour
        valid["is_after_hours"] = (valid["hour"] < 7) | (valid["hour"] > 19)
        valid["domain"] = valid["url"].apply(extract_domain)
        valid["is_wikileaks"] = valid["url"].str.contains("wikileaks", case=False, na=False)

        for sid, group in valid.groupby("session_id"):
            stats = session_http_stats[int(sid)]
            stats["http_count"] += len(group)
            stats["distinct_domains"].update(group["domain"].dropna().unique())
            stats["http_after_hours_count"] += int(group["is_after_hours"].sum())
            stats["wikileaks_flag"] = int(stats["wikileaks_flag"] or group["is_wikileaks"].any())

        print(
            f"HTTP chunk {chunk_number}: {len(chunk):,} rows | "
            f"in-session: {int(is_within_session.sum()):,} | "
            f"outside-session: {int((~is_within_session).sum()):,}"
        )

    print(f"HTTP matched rows: {total_matched:,}; dropped: {total_unmatched:,}")
    return pd.DataFrame(
        [
            {
                "session_id": sid,
                "http_count": stats["http_count"],
                "distinct_domains": len(stats["distinct_domains"]),
                "http_after_hours_count": stats["http_after_hours_count"],
                "wikileaks_flag": stats["wikileaks_flag"],
            }
            for sid, stats in session_http_stats.items()
        ]
    )


def build_session_file_features(sessions_sorted: pd.DataFrame) -> pd.DataFrame:
    file_df = pd.read_csv(
        FILE_PATH,
        usecols=["date", "user", "pc", "filename"],
        parse_dates=["date"],
    )
    file_df_sorted = file_df.sort_values("date").reset_index(drop=True)

    file_matched = pd.merge_asof(
        file_df_sorted,
        sessions_sorted[["session_id", "user", "pc", "logon_time", "session_end"]],
        left_on="date",
        right_on="logon_time",
        by=["user", "pc"],
        direction="backward",
    )
    file_is_within_session = file_matched["date"] <= file_matched["session_end"]
    file_valid = file_matched[file_is_within_session].copy()
    file_valid["hour"] = file_valid["date"].dt.hour
    file_valid["is_after_hours"] = (file_valid["hour"] < 7) | (file_valid["hour"] > 19)
    file_valid["extension"] = (
        file_valid["filename"].str.extract(r"\.([A-Za-z0-9]+)$")[0].str.lower()
    )
    file_valid["is_suspicious_ext"] = file_valid["extension"].isin(["zip", "exe"])

    print(
        f"File rows in-session: {int(file_is_within_session.sum()):,}; "
        f"dropped: {int((~file_is_within_session).sum()):,}"
    )

    session_file_df = (
        file_valid.groupby("session_id")
        .agg(
            file_count=("filename", "count"),
            distinct_extensions=("extension", "nunique"),
            file_after_hours_count=("is_after_hours", "sum"),
            suspicious_ext_flag=("is_suspicious_ext", "any"),
        )
        .reset_index()
    )
    session_file_df["suspicious_ext_flag"] = session_file_df["suspicious_ext_flag"].astype("int8")
    return session_file_df


def attach_session_id(df: pd.DataFrame, sessions_sorted: pd.DataFrame) -> pd.DataFrame:
    df_sorted = df.sort_values("date").reset_index(drop=True)
    matched = pd.merge_asof(
        df_sorted,
        sessions_sorted[["session_id", "user", "pc", "logon_time", "session_end"]],
        left_on="date",
        right_on="logon_time",
        by=["user", "pc"],
        direction="backward",
    )
    matched.index = df_sorted.index
    within = matched["date"] <= matched["session_end"]
    print(f"Attach sessions: in-session {int(within.sum()):,} / {len(matched):,}")
    matched.loc[~within, "session_id"] = pd.NA
    return matched


def main() -> None:
    print("Loading CERT logon data...")
    logon_df = pd.read_csv(LOGON_PATH)
    logon_df["date"] = pd.to_datetime(logon_df["date"], format="%m/%d/%Y %H:%M:%S")
    logon_df["hour"] = logon_df["date"].dt.hour
    logon_df["day_of_week"] = logon_df["date"].dt.dayofweek
    logon_df["is_weekend"] = logon_df["day_of_week"].isin([5, 6]).astype("int8")
    logon_df = logon_df.sort_values("date").reset_index(drop=True)
    logon_df["is_new_pc"] = build_is_new_pc(logon_df)
    logon_df["after_hours"] = ((logon_df["hour"] < 7) | (logon_df["hour"] > 19)).astype("int8")

    print("Loading malicious labels...")
    malicious_ids = load_malicious_ids(ANSWERS_DIR)
    logon_df["true_label"] = logon_df["id"].isin(malicious_ids).astype("int8")

    print("Loading device context...")
    device_df = pd.read_csv(DEVICE_PATH)
    device_df["date"] = pd.to_datetime(device_df["date"], format="%m/%d/%Y %H:%M:%S")
    device_connects = device_df[device_df["activity"] == "Connect"].copy()

    logon_sorted = logon_df.sort_values("date").reset_index(drop=True)
    device_sorted = device_connects.sort_values("date").reset_index(drop=True)
    device_for_join = device_sorted.rename(columns={"date": "device_date", "pc": "device_pc"})

    merged = pd.merge_asof(
        logon_sorted,
        device_for_join[["user", "device_pc", "device_date"]],
        left_on="date",
        right_on="device_date",
        by="user",
        direction="forward",
        tolerance=pd.Timedelta("2h"),
    )
    merged["device_connect_near_logon"] = merged["device_date"].notna().astype("int8")
    logon_df = merged.drop(columns=["device_date", "device_pc"])

    print("Creating time-based split...")
    split_date = logon_df["date"].quantile(0.7)
    train_df_full = logon_df[logon_df["date"] < split_date].copy()
    test_df_full = logon_df[logon_df["date"] >= split_date].copy()

    train_df = train_df_full[train_df_full["activity"] == "Logon"].copy()
    test_df = test_df_full[test_df_full["activity"] == "Logon"].copy()

    print("Computing hour_z...")
    user_hour_stats = train_df.groupby("user")["hour"].agg(["mean", "std"]).reset_index()
    user_hour_stats["std"] = user_hour_stats["std"].replace(0, np.nan).astype("float64")
    train_df["hour_z"] = compute_hour_z(train_df, user_hour_stats)
    test_df["hour_z"] = compute_hour_z(test_df, user_hour_stats)

    print("Building sessions...")
    sessions = build_sessions(logon_df)
    sessions_sorted = sessions.sort_values("logon_time").reset_index(drop=True)

    print("Building HTTP session features...")
    session_http_df = build_session_http_features(sessions_sorted)

    print("Building file session features...")
    session_file_df = build_session_file_features(sessions_sorted)

    print("Attaching session features to train/test...")
    train_df = attach_session_id(train_df, sessions_sorted)
    test_df = attach_session_id(test_df, sessions_sorted)

    session_features = session_http_df.merge(session_file_df, on="session_id", how="outer")
    train_df = train_df.merge(session_features, on="session_id", how="left")
    test_df = test_df.merge(session_features, on="session_id", how="left")

    session_cols = [
        "http_count",
        "distinct_domains",
        "http_after_hours_count",
        "wikileaks_flag",
        "file_count",
        "distinct_extensions",
        "file_after_hours_count",
        "suspicious_ext_flag",
    ]
    train_df[session_cols] = train_df[session_cols].fillna(0)
    test_df[session_cols] = test_df[session_cols].fillna(0)

    feature_cols = [
        "hour",
        "day_of_week",
        "is_weekend",
        "is_new_pc",
        "after_hours",
        "hour_z",
        "device_connect_near_logon",
    ] + session_cols

    X_train = train_df[feature_cols].copy()
    X_test = test_df[feature_cols].copy()
    y_train = train_df["true_label"].copy()
    y_test = test_df["true_label"].copy()

    print(f"NaN check: {int(X_train.isna().sum().sum())} {int(X_test.isna().sum().sum())}")
    print("Training enriched RandomForest model...")
    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=10,
        class_weight="balanced",
        random_state=42,
    )
    model.fit(X_train, y_train)

    y_scores = model.predict_proba(X_test)[:, 1]
    y_pred = (y_scores >= 0.5).astype("int8")

    dashboard_df = test_df.copy()
    dashboard_df["risk_score"] = y_scores
    dashboard_df["predicted_alert"] = y_pred
    dashboard_df["risk_band"] = pd.cut(
        dashboard_df["risk_score"],
        bins=[-0.001, 0.2, 0.5, 0.8, 1.0],
        labels=["Low", "Medium", "High", "Critical"],
    ).astype(str)

    dashboard_cols = [
        "id",
        "date",
        "user",
        "pc",
        "activity",
        "true_label",
        "predicted_alert",
        "risk_score",
        "risk_band",
        "hour",
        "day_of_week",
        "is_weekend",
        "is_new_pc",
        "after_hours",
        "hour_z",
        "device_connect_near_logon",
        "http_count",
        "distinct_domains",
        "http_after_hours_count",
        "wikileaks_flag",
        "file_count",
        "distinct_extensions",
        "file_after_hours_count",
        "suspicious_ext_flag",
    ]
    dashboard_df = dashboard_df[dashboard_cols].sort_values(
        ["predicted_alert", "risk_score"], ascending=[False, False]
    )

    summary = {
        "model_variant": "enriched_random_forest",
        "split_date": split_date.isoformat(),
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "train_malicious": int(y_train.sum()),
        "test_malicious": int(y_test.sum()),
        "predicted_alerts": int(y_pred.sum()),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, y_scores)),
        "pr_auc": float(average_precision_score(y_test, y_scores)),
    }

    importance_df = pd.DataFrame(
        {"feature": feature_cols, "importance": model.feature_importances_}
    ).sort_values("importance", ascending=False)

    csv_path = OUTPUT_DIR / "ueba_dashboard_data.csv"
    summary_path = OUTPUT_DIR / "ueba_dashboard_summary.json"
    importance_path = OUTPUT_DIR / "ueba_feature_importance.csv"

    dashboard_df.to_csv(csv_path, index=False)
    importance_df.to_csv(importance_path, index=False)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Saved dashboard rows to: {csv_path}")
    print(f"Saved summary metrics to: {summary_path}")
    print(f"Saved feature importance to: {importance_path}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
