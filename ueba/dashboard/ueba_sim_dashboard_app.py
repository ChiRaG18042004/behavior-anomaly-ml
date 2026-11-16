from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "ueba_sim_dashboard_data.csv"
SUMMARY_PATH = BASE_DIR / "ueba_sim_dashboard_summary.json"


st.set_page_config(page_title="Synthetic UEBA Dashboard", layout="wide")


@st.cache_data
def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df.dropna(subset=["timestamp"]).copy()
    df["date_only"] = df["timestamp"].dt.date
    return df


@st.cache_data
def load_summary() -> dict:
    if SUMMARY_PATH.exists():
        return json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    return {}


def filter_frame(df: pd.DataFrame) -> pd.DataFrame:
    st.sidebar.header("Filters")

    min_score, max_score = float(df["risk_score"].min()), float(df["risk_score"].max())
    score_range = st.sidebar.slider(
        "Risk Score Range",
        min_value=float(round(min_score, 2)),
        max_value=float(round(max_score, 2)),
        value=(float(round(min_score, 2)), float(round(max_score, 2))),
    )

    users = ["All"] + sorted(df["user_id"].unique().tolist())
    selected_user = st.sidebar.selectbox("User", users)
    event_types = sorted(df["event_type"].unique().tolist())
    selected_types = st.sidebar.multiselect("Event Types", event_types, default=event_types)
    risk_bands = sorted(df["risk_band"].dropna().unique().tolist())
    selected_bands = st.sidebar.multiselect("Risk Bands", risk_bands, default=risk_bands)
    alert_mode = st.sidebar.selectbox(
        "Alert View", ["All rows", "Predicted anomalies only", "True anomalies only"]
    )

    filtered = df[
        (df["risk_score"] >= score_range[0]) & (df["risk_score"] <= score_range[1])
    ].copy()
    if selected_user != "All":
        filtered = filtered[filtered["user_id"] == selected_user]
    if selected_types:
        filtered = filtered[filtered["event_type"].isin(selected_types)]
    if selected_bands:
        filtered = filtered[filtered["risk_band"].isin(selected_bands)]
    if alert_mode == "Predicted anomalies only":
        filtered = filtered[filtered["predicted_anomaly"] == 1]
    elif alert_mode == "True anomalies only":
        filtered = filtered[filtered["is_anomaly"] == 1]

    return filtered.sort_values("risk_score", ascending=False)


def main() -> None:
    st.title("Synthetic UEBA Hybrid Dashboard")
    st.caption(
        "Built from the current ueba_pipeline notebook: simulated users, Isolation Forest, "
        "and a hybrid risk score that combines model output with behavioral signals."
    )

    if not DATA_PATH.exists():
        st.error(
            "Dashboard data not found. Run "
            "`C:\\Users\\Asus\\Desktop\\UEBA\\venv\\Scripts\\python.exe "
            "C:\\Users\\Asus\\Desktop\\UEBA\\dashboard\\build_ueba_sim_dashboard_data.py` first."
        )
        return

    df = load_data()
    summary = load_summary()
    filtered = filter_frame(df)

    top = st.columns(5)
    top[0].metric("Test Rows", f"{len(df):,}")
    top[1].metric("True Anomalies", f"{int(df['is_anomaly'].sum()):,}")
    top[2].metric("Predicted Anomalies", f"{int(df['predicted_anomaly'].sum()):,}")
    top[3].metric("Unique Alerted Users", f"{df.loc[df['predicted_anomaly'] == 1, 'user_id'].nunique():,}")
    top[4].metric("Top 50 Caught", f"{summary.get('top_50_true_anomalies', 0):,}")

    if summary:
        st.info(
            f"Model: {summary.get('model_variant', 'unknown')} | "
            f"Threshold: {summary.get('validation_threshold', 0):.4f} | "
            f"Contamination: {summary.get('contamination', 0):.2f} | "
            f"Precision: {summary.get('test_precision', 0):.3f} | "
            f"Recall: {summary.get('test_recall', 0):.3f}"
        )

    left, right = st.columns([1.3, 1])

    with left:
        st.subheader("Top Alerts")
        table_cols = [
            "timestamp",
            "user_id",
            "event_type",
            "risk_score",
            "risk_band",
            "predicted_anomaly",
            "is_anomaly",
            "dominant_signal",
        ]
        st.dataframe(filtered[table_cols].head(500), use_container_width=True, height=430)

    with right:
        st.subheader("Riskiest Users")
        risky_users = (
            filtered.groupby("user_id")
            .agg(
                predicted_anomalies=("predicted_anomaly", "sum"),
                true_anomalies=("is_anomaly", "sum"),
                avg_risk_score=("risk_score", "mean"),
                max_risk_score=("risk_score", "max"),
            )
            .sort_values(["predicted_anomalies", "max_risk_score"], ascending=False)
            .head(15)
            .reset_index()
        )
        st.dataframe(risky_users, use_container_width=True, height=430)

    st.subheader("Predicted Alerts Over Time")
    alerts_by_day = (
        filtered[filtered["predicted_anomaly"] == 1]
        .groupby("date_only")
        .size()
        .reset_index(name="alerts")
    )
    if not alerts_by_day.empty:
        st.line_chart(alerts_by_day.set_index("date_only"))
    else:
        st.write("No predicted anomalies match the current filters.")

    if filtered.empty:
        st.warning("No rows match the current filters. Loosen the filters to see the drill-down view.")
        return

    user_choice = st.selectbox(
        "Drill Down Into One User", sorted(filtered["user_id"].unique().tolist())
    )
    user_view = filtered[filtered["user_id"] == user_choice].sort_values("timestamp")

    st.subheader(f"User Timeline: {user_choice}")
    st.dataframe(
        user_view[
            [
                "timestamp",
                "event_type",
                "risk_score",
                "predicted_anomaly",
                "is_anomaly",
                "dominant_signal",
            ]
        ],
        use_container_width=True,
        height=330,
    )

    st.subheader("Notebook Metrics")
    metric_rows = pd.DataFrame(
        [
            ("Validation accuracy", summary.get("validation_accuracy")),
            ("Validation precision", summary.get("validation_precision")),
            ("Validation recall", summary.get("validation_recall")),
            ("Validation F1", summary.get("validation_f1")),
            ("Test accuracy", summary.get("test_accuracy")),
            ("Test precision", summary.get("test_precision")),
            ("Test recall", summary.get("test_recall")),
            ("Test F1", summary.get("test_f1")),
            ("Test ROC-AUC", summary.get("test_roc_auc")),
        ],
        columns=["metric", "value"],
    )
    st.dataframe(metric_rows, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
