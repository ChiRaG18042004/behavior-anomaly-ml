from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "ueba_dashboard_data.csv"
SUMMARY_PATH = BASE_DIR / "ueba_dashboard_summary.json"
IMPORTANCE_PATH = BASE_DIR / "ueba_feature_importance.csv"


st.set_page_config(page_title="UEBA Dashboard", layout="wide")


@st.cache_data
def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH, parse_dates=["date"])
    df["date_only"] = df["date"].dt.date
    return df


@st.cache_data
def load_summary() -> dict:
    if SUMMARY_PATH.exists():
        return json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    return {}


@st.cache_data
def load_importance() -> pd.DataFrame:
    if IMPORTANCE_PATH.exists():
        return pd.read_csv(IMPORTANCE_PATH)
    return pd.DataFrame(columns=["feature", "importance"])


def filter_frame(df: pd.DataFrame) -> pd.DataFrame:
    st.sidebar.header("Filters")

    min_score, max_score = float(df["risk_score"].min()), float(df["risk_score"].max())
    score_threshold = st.sidebar.slider(
        "Minimum Risk Score",
        min_value=min_score,
        max_value=max_score,
        value=min_score,
    )

    users = ["All"] + sorted(df["user"].unique().tolist())
    pcs = ["All"] + sorted(df["pc"].unique().tolist())
    selected_user = st.sidebar.selectbox("User", users)
    selected_pc = st.sidebar.selectbox("PC", pcs)
    alert_mode = st.sidebar.selectbox("Alert View", ["All rows", "Predicted alerts only"])
    risk_bands = st.sidebar.multiselect(
        "Risk Bands",
        options=sorted(df["risk_band"].dropna().unique().tolist()),
        default=sorted(df["risk_band"].dropna().unique().tolist()),
    )

    filtered = df[df["risk_score"] >= score_threshold].copy()
    if selected_user != "All":
        filtered = filtered[filtered["user"] == selected_user]
    if selected_pc != "All":
        filtered = filtered[filtered["pc"] == selected_pc]
    if alert_mode == "Predicted alerts only":
        filtered = filtered[filtered["predicted_alert"] == 1]
    if risk_bands:
        filtered = filtered[filtered["risk_band"].isin(risk_bands)]

    return filtered.sort_values("risk_score", ascending=False)


def main() -> None:
    st.title("UEBA Insider Threat Dashboard")
    st.caption("Dashboard built from the enriched logon-only RandomForest model with session, HTTP, and file features.")

    if not DATA_PATH.exists():
        st.error(
            "Dashboard data not found. Run `py -3.14 outputs\\build_ueba_dashboard_data.py` first."
        )
        return

    df = load_data()
    summary = load_summary()
    importance_df = load_importance()
    filtered = filter_frame(df)

    top = st.columns(5)
    top[0].metric("Test Rows", f"{len(df):,}")
    top[1].metric("Predicted Alerts", f"{int(df['predicted_alert'].sum()):,}")
    top[2].metric("Unique Alerted Users", f"{df.loc[df['predicted_alert'] == 1, 'user'].nunique():,}")
    top[3].metric("Known Malicious In Test", f"{int(df['true_label'].sum()):,}")
    top[4].metric("Filtered Rows", f"{len(filtered):,}")

    if summary:
        st.info(
            f"Model: {summary.get('model_variant', 'unknown')} | "
            "Time split: "
            f"{summary.get('split_date', 'unknown')} | "
            f"Precision: {summary.get('precision', 0):.3f} | "
            f"Recall: {summary.get('recall', 0):.3f} | "
            f"PR-AUC: {summary.get('pr_auc', 0):.3f}"
        )
    else:
        st.info(
            "Time split: "
            "unknown | Precision: unknown | Recall: unknown | PR-AUC: unknown"
        )

    left, right = st.columns([1.1, 1])

    with left:
        st.subheader("Top Alerts")
        table_cols = [
            "date",
            "user",
            "pc",
            "risk_score",
            "risk_band",
            "predicted_alert",
            "true_label",
            "after_hours",
            "is_new_pc",
            "device_connect_near_logon",
            "hour_z",
            "wikileaks_flag",
            "http_count",
            "distinct_domains",
            "http_after_hours_count",
            "file_count",
            "distinct_extensions",
            "file_after_hours_count",
            "suspicious_ext_flag",
        ]
        st.dataframe(filtered[table_cols].head(500), use_container_width=True, height=420)

    with right:
        st.subheader("Top Risky Users")
        risky_users = (
            filtered.groupby("user")
            .agg(
                alerts=("predicted_alert", "sum"),
                avg_score=("risk_score", "mean"),
                max_score=("risk_score", "max"),
            )
            .sort_values(["alerts", "max_score"], ascending=False)
            .head(15)
            .reset_index()
        )
        st.dataframe(risky_users, use_container_width=True, height=420)

    chart_left, chart_right = st.columns(2)

    with chart_left:
        st.subheader("Alerts Over Time")
        alerts_by_day = (
            filtered.groupby("date_only")["predicted_alert"].sum().reset_index(name="alerts")
        )
        if not alerts_by_day.empty:
            st.line_chart(alerts_by_day.set_index("date_only"))
        else:
            st.write("No rows match the current filters.")

    with chart_right:
        st.subheader("Risk Score Distribution")
        score_bins = pd.cut(
            filtered["risk_score"],
            bins=[-0.001, 0.2, 0.5, 0.8, 1.0],
            labels=["Low", "Medium", "High", "Critical"],
        )
        risk_counts = score_bins.value_counts().sort_index()
        st.bar_chart(risk_counts)

    if filtered.empty:
        st.warning("No rows match the current filters. Loosen the filters to see the user drill-down.")
        return

    user_choice = st.selectbox("Drill Down Into One User", sorted(filtered["user"].unique().tolist()))
    user_view = filtered[filtered["user"] == user_choice].sort_values("date")

    st.subheader(f"User Timeline: {user_choice}")
    st.dataframe(
        user_view[
            [
                "date",
                "pc",
                "risk_score",
                "predicted_alert",
                "true_label",
                "after_hours",
                "is_new_pc",
                "device_connect_near_logon",
                "hour_z",
                "wikileaks_flag",
                "http_count",
                "distinct_domains",
                "file_count",
                "suspicious_ext_flag",
            ]
        ],
        use_container_width=True,
        height=320,
    )

    if not importance_df.empty:
        st.subheader("Feature Importance")
        st.bar_chart(importance_df.set_index("feature"))


if __name__ == "__main__":
    main()
