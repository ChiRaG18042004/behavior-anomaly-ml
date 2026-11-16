from __future__ import annotations

import sqlite3

import altair as alt
import pandas as pd
import streamlit as st

from live_ueba_engine import DB_PATH, get_metadata


st.set_page_config(page_title="Live UEBA Monitor", layout="wide")

# ---------------------------------------------------------------------------
# Design tokens
# ---------------------------------------------------------------------------
# Softened "corporate BI" palette in place of the previous neon terminal
# colors. A single set of accent hues is shared across both themes (rather
# than a dark/light split) because they're mid-tone enough to hold contrast
# either way, and chip backgrounds use low-alpha rgba so they blend into
# whichever page color sits behind them instead of needing per-theme values.

RISK_COLORS = {
    "Critical": {"bg": "rgba(213, 94, 86, 0.16)", "fg": "#c85f59"},
    "High": {"bg": "rgba(214, 156, 74, 0.16)", "fg": "#c1873f"},
    "Medium": {"bg": "rgba(196, 168, 55, 0.18)", "fg": "#ab9440"},
    "Low": {"bg": "rgba(79, 163, 115, 0.16)", "fg": "#4f9c73"},
    # Matches the gray _score_cell_html/_ring_card_html already fell back to
    # for this band before it had a real entry here - same color, now a
    # first-class band instead of an unhandled fallback.
    "Building Baseline": {"bg": "rgba(139, 148, 158, 0.14)", "fg": "#8b949e"},
}
# "Building Baseline" is last on purpose: it isn't a risk level between Low
# and nothing, it's "no judgement made yet" - keeping it out of the
# Critical->Low ordering while still giving it a slot in the distribution
# chart and the filter dropdown, where it was previously just missing.
RISK_ORDER = ["Critical", "High", "Medium", "Low", "Building Baseline"]

KPI_ACCENTS = {
    "events": "#4d7ea8",
    "alerts": "#c98a3e",
    "critical": "#c1615c",
    "users": "#8567ab",
}

# How many of each user's most recent events count toward "currently
# flagged" for the Alerted Users KPI. 1 (just the latest event) is the
# purest snapshot but flickers a user in/out of the count on every single
# 2s refresh as new events land; a small window smooths that out while
# still meaning "recently", not "ever, across this user's whole history".
RECENT_WINDOW = 5

SIGNAL_BAR_COLOR = "#4d7ea8"

# ---------------------------------------------------------------------------
# Light / dark theme tokens. Everything in CUSTOM_CSS and the Altair chart
# helpers reads from whichever of these is active (st.session_state
# "theme_mode") instead of hardcoded colors, so the whole page - including
# native Streamlit chrome we don't directly control - flips together.
# card_shadow + a solid (not translucent) bg_card give panels the "elevated
# white card on an off-white page" look of a typical BI dashboard, rather
# than the previous flat/borderless treatment.
# ---------------------------------------------------------------------------

THEMES = {
    "dark": {
        "bg_app": "#0e1117",
        "bg_card": "#151a23",
        "bg_card_soft": "rgba(255,255,255,0.02)",
        "bg_hover": "rgba(255,255,255,0.025)",
        "bg_track": "rgba(255,255,255,0.08)",
        "bg_input": "rgba(255,255,255,0.03)",
        "bg_header": "#0d1117",
        "border": "rgba(255,255,255,0.08)",
        "border_strong": "rgba(255,255,255,0.14)",
        "text_primary": "#e6edf3",
        "text_secondary": "#c9d1d9",
        "text_muted": "#8b949e",
        "text_faint": "#6b7480",
        "tag_bg": "rgba(77,126,168,0.18)",
        "grid": "rgba(255,255,255,0.06)",
        "axis": "rgba(255,255,255,0.10)",
        "card_shadow": "0 1px 2px rgba(0,0,0,0.35)",
    },
    "light": {
        "bg_app": "#f4f6f8",
        "bg_card": "#ffffff",
        "bg_card_soft": "#fafbfc",
        "bg_hover": "rgba(0,0,0,0.03)",
        "bg_track": "rgba(0,0,0,0.07)",
        "bg_input": "#ffffff",
        "bg_header": "#f4f6f8",
        "border": "rgba(0,0,0,0.08)",
        "border_strong": "rgba(0,0,0,0.16)",
        "text_primary": "#1f2937",
        "text_secondary": "#374151",
        "text_muted": "#6b7280",
        "text_faint": "#8a94a3",
        "tag_bg": "rgba(77,126,168,0.12)",
        "grid": "rgba(0,0,0,0.07)",
        "axis": "rgba(0,0,0,0.15)",
        "card_shadow": "0 1px 3px rgba(16,24,40,0.07), 0 1px 2px rgba(16,24,40,0.05)",
    },
}


def current_theme_mode() -> str:
    """Single source of truth for the active mode, readable both from the
    top-level script and from inside the auto-refreshing fragment below."""
    return st.session_state.get("theme_mode", "dark")


def current_theme_tokens() -> dict:
    return THEMES[current_theme_mode()]


def build_custom_css(mode: str) -> str:
    t = THEMES[mode]
    return f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;600;700&display=swap');

/* App-wide background/text so light mode isn't just the cards flipping
   while the page shell stays dark. Inter for headers/labels gives the
   "corporate BI" feel; JetBrains Mono is kept for numbers/scores below. */
[data-testid="stAppViewContainer"],
[data-testid="stHeader"] {{
    background-color: {t['bg_app']} !important;
    font-family: 'Inter', sans-serif;
}}
[data-testid="stAppViewContainer"] h1,
[data-testid="stAppViewContainer"] h2,
[data-testid="stAppViewContainer"] h3,
[data-testid="stAppViewContainer"] p,
[data-testid="stAppViewContainer"] span,
[data-testid="stAppViewContainer"] label,
[data-testid="stAppViewContainer"] li {{
    color: {t['text_secondary']};
}}
[data-testid="stAppViewContainer"] h1,
[data-testid="stAppViewContainer"] h2,
[data-testid="stAppViewContainer"] h3 {{
    font-family: 'Inter', sans-serif;
    font-weight: 700;
    color: {t['text_primary']};
}}

/* ---- Breathing room / spacious layout ---- */
.block-container {{
    padding-top: 2.2rem;
    padding-bottom: 3rem;
    max-width: 1440px;
}}
[data-testid="stVerticalBlockBorderWrapper"] {{
    margin-bottom: 28px;
    background: {t['bg_card']};
    border-radius: 14px;
    box-shadow: {t['card_shadow']};
}}
[data-testid="stVerticalBlockBorderWrapper"] > div {{
    padding: 10px 8px;
}}
[data-testid="stHorizontalBlock"] {{
    gap: 28px;
    margin-bottom: 4px;
}}
[data-testid="stAppViewContainer"] h2,
[data-testid="stAppViewContainer"] h3 {{
    margin-top: 4px;
    margin-bottom: 18px;
}}
.panel-eyebrow {{
    margin-top: 4px;
}}
[data-testid="stExpander"] {{
    margin-top: 10px;
}}

.kpi-card {{
    background: {t['bg_card']};
    border: 1px solid {t['border']};
    border-top: 3px solid var(--accent, #4d7ea8);
    border-radius: 14px;
    padding: 20px 22px;
    margin-bottom: 8px;
    box-shadow: {t['card_shadow']};
}}
.kpi-label {{
    font-size: 0.72rem;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: {t['text_muted']};
    margin-bottom: 14px;
    font-weight: 600;
}}
.kpi-icon {{
    margin-right: 6px;
}}

/* ---- Donut/ring KPI treatment. The ring's filled arc is a real ratio
   (computed in Python and passed in as --pct), not decoration - see
   render_kpi_cards / render_stat_cards. ---- */
.kpi-ring-wrap {{
    display: flex;
    align-items: center;
    gap: 16px;
}}
.kpi-ring {{
    --size: 70px;
    width: var(--size);
    height: var(--size);
    border-radius: 50%;
    background: conic-gradient(var(--ring-color, #4d7ea8) calc(var(--pct) * 1%), {t['bg_track']} 0);
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
}}
.kpi-ring-inner {{
    width: calc(var(--size) - 14px);
    height: calc(var(--size) - 14px);
    border-radius: 50%;
    background: {t['bg_card']};
    display: flex;
    align-items: center;
    justify-content: center;
    font-family: 'JetBrains Mono', monospace;
    font-weight: 700;
    font-size: 0.76rem;
    color: {t['text_primary']};
    text-align: center;
}}
.kpi-body {{
    flex: 1;
    min-width: 0;
}}
.kpi-value-small {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.15rem;
    font-weight: 700;
    line-height: 1.1;
}}
.kpi-caption {{
    font-size: 0.7rem;
    color: {t['text_faint']};
    margin-top: 4px;
}}
.kpi-value {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 2.1rem;
    font-weight: 700;
    line-height: 1;
}}
.kpi-delta {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    margin-top: 6px;
    color: {t['text_faint']};
}}
.kpi-delta.up {{ color: #4f9c73; }}
.live-dot {{
    display: inline-block;
    width: 9px;
    height: 9px;
    border-radius: 50%;
    background: #4f9c73;
    margin-right: 8px;
    box-shadow: 0 0 0 rgba(79, 163, 115, 0.6);
    animation: pulse 1.8s infinite;
    vertical-align: middle;
}}
@keyframes pulse {{
    0% {{ box-shadow: 0 0 0 0 rgba(79, 163, 115, 0.55); }}
    70% {{ box-shadow: 0 0 0 9px rgba(79, 163, 115, 0); }}
    100% {{ box-shadow: 0 0 0 0 rgba(79, 163, 115, 0); }}
}}
.panel-eyebrow {{
    font-size: 0.72rem;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: {t['text_muted']};
    margin-bottom: -6px;
}}
.bar-row {{
    display: flex;
    align-items: center;
    margin-bottom: 16px;
}}
.bar-label {{
    width: 130px;
    font-size: 0.82rem;
    color: {t['text_secondary']};
    flex-shrink: 0;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}}
.bar-track {{
    flex: 1;
    background: {t['bg_track']};
    border-radius: 4px;
    height: 18px;
    margin: 0 10px;
    overflow: hidden;
}}
.bar-fill {{
    height: 100%;
    border-radius: 4px;
}}
.bar-value {{
    width: 56px;
    text-align: right;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.82rem;
    font-weight: 600;
}}

/* ---- Mini inline bars used inside table rows (score column, riskiest
   users' max-risk column) so a row reads its own relative magnitude
   instead of a raw number sitting alone - the "colored bar embedded in
   the table" treatment from the reference dashboards. ---- */
.mini-bar-track {{
    width: 64px;
    height: 5px;
    border-radius: 3px;
    background: {t['bg_track']};
    margin: 5px 0 6px;
    overflow: hidden;
}}
.mini-bar-fill {{
    height: 100%;
    border-radius: 3px;
}}

/* ---- Log-style rows ---- */
.log-table {{
    overflow-y: auto;
    display: flex;
    flex-direction: column;
    gap: 6px;
}}
.log-row {{
    display: grid;
    border-radius: 8px;
    border-left: 3px solid transparent;
    background: {t['bg_card_soft']};
}}
.log-row:not(.log-header):hover {{
    background: {t['bg_hover']};
}}
.log-row.log-header {{
    position: sticky;
    top: 0;
    background: {t['bg_card']};
    border-left-color: transparent;
    padding-bottom: 4px;
    margin-bottom: 4px;
    z-index: 1;
}}
.log-cell {{
    padding: 12px 16px;
    font-size: 0.82rem;
    color: {t['text_secondary']};
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
    display: flex;
    align-items: center;
}}
.log-cell.log-head {{
    font-size: 0.66rem;
    color: {t['text_faint']};
    font-weight: 600;
    letter-spacing: 0.04em;
    padding-top: 0;
    padding-bottom: 6px;
}}
.risk-chip {{
    display: inline-block;
    padding: 3px 10px;
    border-radius: 20px;
    font-size: 0.66rem;
    font-weight: 700;
    letter-spacing: 0.02em;
    margin-top: 2px;
}}
.log-cell.log-mono {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.78rem;
}}
.log-cell:first-child {{
    padding-left: 9px;
}}
.log-cell.log-stack {{
    flex-direction: column;
    align-items: flex-start;
    justify-content: center;
    gap: 2px;
    white-space: normal;
}}
.log-cell.log-stack.log-right {{
    align-items: flex-end;
    text-align: right;
}}
.log-primary {{
    font-family: 'JetBrains Mono', monospace;
    font-weight: 600;
    font-size: 0.82rem;
    color: {t['text_primary']};
}}
.log-secondary {{
    font-size: 0.72rem;
    color: {t['text_muted']};
}}
.log-score {{
    font-family: 'JetBrains Mono', monospace;
    font-weight: 700;
    font-size: 0.88rem;
}}
.log-score-sub {{
    font-size: 0.66rem;
}}
.log-signal {{
    color: {t['text_muted']};
    font-size: 0.78rem;
}}
.log-time {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    color: {t['text_muted']};
    justify-content: flex-end;
}}
.empty-note {{
    padding: 18px 4px;
    color: {t['text_faint']};
    font-size: 0.85rem;
}}

/* ---- Native widget chrome ---- */
[data-testid="stMultiSelect"] [data-baseweb="select"],
[data-testid="stSelectbox"] [data-baseweb="select"],
[data-testid="stTextInput"] input {{
    background-color: {t['bg_input']} !important;
    border-color: {t['border']} !important;
    border-radius: 6px !important;
    color: {t['text_secondary']} !important;
}}
[data-baseweb="tag"] {{
    background-color: {t['tag_bg']} !important;
    border-radius: 4px !important;
}}
[data-testid="stExpander"] {{
    background: {t['bg_card_soft']};
    border: 1px solid {t['border']} !important;
    border-radius: 10px !important;
}}
[data-testid="stExpander"] summary {{
    font-size: 0.85rem;
    color: {t['text_secondary']};
}}
label[data-testid="stWidgetLabel"] p {{
    font-size: 0.72rem;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: {t['text_muted']};
}}
</style>
"""


# ---------------------------------------------------------------------------
# Data loading (unchanged from original)
# ---------------------------------------------------------------------------


def load_events() -> pd.DataFrame:
    if not DB_PATH.exists():
        return pd.DataFrame()
    with sqlite3.connect(DB_PATH) as connection:
        df = pd.read_sql_query("SELECT * FROM live_events ORDER BY stream_id DESC", connection)
    if not df.empty:
        # Generated events may include fractional seconds while others do not.
        df["timestamp"] = pd.to_datetime(df["timestamp"], format="mixed", errors="coerce")
        df = df.dropna(subset=["timestamp"]).copy()
    return df


# ---------------------------------------------------------------------------
# Small numeric helpers shared by the ring cards
# ---------------------------------------------------------------------------


def _pct(n, d) -> int:
    """Ratio as an int 0-100, floored at 2 so a non-zero ratio always shows
    a sliver of ring rather than looking indistinguishable from empty."""
    if not d:
        return 0
    return max(2, min(100, round(n / d * 100)))


def _abbrev(n) -> str:
    """Compact form for the small number that sits inside the ring itself
    (e.g. 56139 -> '56.1K'); the exact value is shown in full next to it."""
    n = float(n)
    if n >= 1_000_000:
        return f"{n / 1_000_000:.1f}M"
    if n >= 1_000:
        return f"{n / 1_000:.1f}K"
    return f"{n:,.0f}"


# ---------------------------------------------------------------------------
# Styling helpers
# ---------------------------------------------------------------------------


def _ring_card_html(icon: str, label: str, value_str: str, value_display: str,
                     pct: float, color: str, caption: str, delta_html: str = "") -> str:
    # Built as one continuous string (no embedded newlines/indentation) on
    # purpose: st.markdown runs unsafe_allow_html content through a markdown
    # parser first, and an indented line following a blank line (which is
    # what {delta_html}="" produced here) gets read as a code block, so the
    # tags print literally instead of rendering. Every other HTML-builder in
    # this file already follows this single-line pattern for that reason.
    return (
        f'<div class="kpi-card" style="--accent:{color};">'
        f'<div class="kpi-label"><span class="kpi-icon">{icon}</span>{label}</div>'
        f'<div class="kpi-ring-wrap">'
        f'<div class="kpi-ring" style="--pct:{pct}; --ring-color:{color};">'
        f'<div class="kpi-ring-inner">{value_display}</div>'
        f'</div>'
        f'<div class="kpi-body">'
        f'<div class="kpi-value-small" style="color:{color};">{value_str}</div>'
        f'<div class="kpi-caption">{caption}</div>'
        f'{delta_html}'
        f'</div>'
        f'</div>'
        f'</div>'
    )


def _score_cell_html(score: float, band: str, is_alert: bool) -> str:
    colors = RISK_COLORS.get(band, {})
    fg = colors.get("fg", "#8b949e")
    bg = colors.get("bg", "rgba(139,148,158,0.16)")
    tag = f"{band} \u00b7 alert" if is_alert else band
    pct = max(3, min(100, score))
    return (
        f'<div class="log-score" style="color:{fg};">{score:.2f}</div>'
        f'<div class="mini-bar-track"><div class="mini-bar-fill" '
        f'style="width:{pct:.0f}%; background:{fg};"></div></div>'
        f'<span class="risk-chip" style="color:{fg}; background:{bg};">{tag}</span>'
    )


def render_event_log_table(df: pd.DataFrame, max_rows: int = 100, height: int = 350) -> None:
    """Custom HTML log-viewer table: two-line rows (user+event, score+band)
    with a risk-band-colored left accent bar and a mini bar under the score
    showing it as a share of the 0-100 scale."""
    if df.empty:
        st.markdown('<div class="empty-note">No events match the current filters.</div>', unsafe_allow_html=True)
        return

    rows_df = df.head(max_rows).copy()
    cols = ["timestamp", "user_id", "event_type", "risk_score", "risk_band", "predicted_anomaly", "dominant_signal"]
    rows_df = rows_df[cols]

    template = "1.3fr 0.9fr 0.85fr 1.05fr"
    labels = ["User and event", "Signal", "Score", "Time"]
    header = "".join(f'<div class="log-cell log-head">{label}</div>' for label in labels)

    body = []
    for row in rows_df.itertuples(index=False):
        accent = RISK_COLORS.get(row.risk_band, {}).get("fg", "#5c6773")
        is_alert = bool(row.predicted_anomaly)
        cells = [
            f'<div class="log-cell log-stack">'
            f'<div class="log-primary">{row.user_id}</div>'
            f'<div class="log-secondary">{row.event_type}</div>'
            f'</div>',
            f'<div class="log-cell log-signal">{row.dominant_signal}</div>',
            f'<div class="log-cell log-stack log-right">{_score_cell_html(row.risk_score, row.risk_band, is_alert)}</div>',
            f'<div class="log-cell log-time">{row.timestamp:%b %d, %H:%M:%S}</div>',
        ]
        body.append(
            f'<div class="log-row" style="grid-template-columns:{template}; border-left-color:{accent};">'
            f'{"".join(cells)}</div>'
        )

    st.markdown(
        f'<div class="log-table" style="max-height:{height}px;">'
        f'<div class="log-row log-header" style="grid-template-columns:{template};">{header}</div>'
        f'{"".join(body)}'
        f'</div>',
        unsafe_allow_html=True,
    )


def render_users_log_table(df: pd.DataFrame) -> None:
    """Same log-table treatment for the Riskiest Users detail table, with a
    mini bar added under the max-risk score."""
    if df.empty:
        st.markdown('<div class="empty-note">No users in the stream yet.</div>', unsafe_allow_html=True)
        return

    template = "1.2fr 0.8fr 1.1fr 1.2fr"
    labels = ["User", "Alerts", "Max risk", "Latest signal"]
    header = "".join(f'<div class="log-cell log-head">{label}</div>' for label in labels)
    accent = KPI_ACCENTS["critical"]

    body = []
    for row in df.itertuples(index=False):
        pct = max(3, min(100, row.max_risk))
        cells = [
            f'<div class="log-cell log-mono">{row.user_id}</div>',
            f'<div class="log-cell log-mono">{int(row.alerts):,}</div>',
            (
                f'<div class="log-cell log-stack">'
                f'<div class="log-mono" style="color:{accent};">{row.max_risk:.2f}</div>'
                f'<div class="mini-bar-track"><div class="mini-bar-fill" '
                f'style="width:{pct:.0f}%; background:{accent};"></div></div>'
                f'</div>'
            ),
            f'<div class="log-cell">{row.latest_signal}</div>',
        ]
        body.append(f'<div class="log-row" style="grid-template-columns:{template};">{"".join(cells)}</div>')

    st.markdown(
        f'<div class="log-table" style="max-height:320px;">'
        f'<div class="log-row log-header" style="grid-template-columns:{template};">{header}</div>'
        f'{"".join(body)}'
        f'</div>',
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Altair chart helpers (unchanged mechanics; colors now come from the
# softened KPI_ACCENTS / SIGNAL_BAR_COLOR above)
# ---------------------------------------------------------------------------

def _themed_chart(chart: alt.Chart, height: int) -> alt.Chart:
    t = current_theme_tokens()
    return (
        chart.properties(height=height, background="transparent")
        .configure_view(strokeWidth=0)
        .configure_axis(
            labelColor=t["text_muted"],
            tickColor=t["axis"],
            domainColor=t["axis"],
            gridColor=t["grid"],
            labelFontSize=11,
        )
        .configure_legend(labelColor=t["text_secondary"], titleColor=t["text_muted"], labelFontSize=11)
    )


def render_altair(chart: alt.Chart) -> None:
    """theme=None keeps our own dark styling; Streamlit's default 'streamlit'
    theme would otherwise override the custom colors/backgrounds above."""
    st.altair_chart(chart, width="stretch", theme=None)


def hour_of_day_chart(hourly: pd.Series) -> alt.Chart:
    data = hourly.rename("count").rename_axis("hour").reset_index()
    chart = (
        alt.Chart(data)
        .mark_bar(color=SIGNAL_BAR_COLOR, cornerRadiusTopLeft=2, cornerRadiusTopRight=2)
        .encode(
            x=alt.X("hour:O", title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("count:Q", title=None),
            tooltip=[alt.Tooltip("hour:O", title="Hour"), alt.Tooltip("count:Q", title="Events")],
        )
    )
    return _themed_chart(chart, height=240)


def risk_over_time_chart(user_events: pd.DataFrame) -> alt.Chart:
    data = user_events[["timestamp", "risk_score"]]
    chart = (
        alt.Chart(data)
        .mark_line(color=KPI_ACCENTS["events"], strokeWidth=2, interpolate="monotone")
        .encode(
            x=alt.X("timestamp:T", title=None, axis=alt.Axis(format="%b %Y")),
            y=alt.Y("risk_score:Q", title=None),
            tooltip=[alt.Tooltip("timestamp:T", format="%Y-%m-%d %H:%M"), alt.Tooltip("risk_score:Q", format=".1f")],
        )
    )
    return _themed_chart(chart, height=240)


def alert_rate_chart(daily: pd.DataFrame) -> alt.Chart:
    data = daily.rename_axis("timestamp").reset_index().melt("timestamp", var_name="series", value_name="value")
    color_scale = alt.Scale(domain=["events", "alerts"], range=[KPI_ACCENTS["events"], KPI_ACCENTS["critical"]])
    chart = (
        alt.Chart(data)
        .mark_line(strokeWidth=2, interpolate="monotone")
        .encode(
            x=alt.X("timestamp:T", title=None, axis=alt.Axis(format="%b %d")),
            y=alt.Y("value:Q", title=None),
            color=alt.Color("series:N", scale=color_scale, legend=alt.Legend(title=None, orient="top")),
            tooltip=["timestamp:T", "series:N", "value:Q"],
        )
    )
    return _themed_chart(chart, height=280)


def render_stat_cards(user_events: pd.DataFrame, user_alerts: pd.DataFrame) -> None:
    """Ring-card treatment for the User Drill-Down's four stats. Total
    Events is a full ring (the user's whole history is the baseline);
    Total Alerts reads as a share of that baseline; the two score cards
    read their ring straight off the 0-100 risk scale, so every ring here
    means something rather than being purely decorative."""
    total_events = len(user_events)
    total_alerts = len(user_alerts)
    avg_score = float(user_events["risk_score"].mean()) if total_events else 0.0
    peak_score = float(user_events["risk_score"].max()) if total_events else 0.0
    alert_pct = _pct(total_alerts, total_events)

    items = [
        ("📋", "Total Events", f"{total_events:,}", _abbrev(total_events), 100,
         KPI_ACCENTS["events"], "this user's full history"),
        ("🚨", "Total Alerts", f"{total_alerts:,}", _abbrev(total_alerts), alert_pct,
         KPI_ACCENTS["alerts"], f"{alert_pct}% of their events"),
        ("📊", "Avg Risk Score", f"{avg_score:.1f}", f"{avg_score:.0f}", max(2, min(100, avg_score)),
         KPI_ACCENTS["users"], "out of 100"),
        ("🔺", "Peak Risk Score", f"{peak_score:.1f}", f"{peak_score:.0f}", max(2, min(100, peak_score)),
         KPI_ACCENTS["critical"], "out of 100"),
    ]
    cols = st.columns(4)
    for col, (icon, label, value_str, value_display, pct, color, caption) in zip(cols, items):
        with col:
            st.markdown(
                _ring_card_html(icon, label, value_str, value_display, pct, color, caption),
                unsafe_allow_html=True,
            )


def render_horizontal_bars(items, unit_max=None, value_fmt="{:.0f}") -> None:
    """items: list of (label, value, color) tuples rendered as horizontal bars.
    Pure HTML/CSS so it never depends on the installed Streamlit/plotting
    version - the two version-mismatch errors already hit this session are
    exactly what this sidesteps."""
    values = [v for _, v, _ in items]
    max_val = unit_max or (max(values) if values else 1) or 1
    rows = []
    for label, value, color in items:
        pct = 0 if not max_val else max(2, min(100, (value / max_val) * 100))
        rows.append(
            f'<div class="bar-row">'
            f'<div class="bar-label">{label}</div>'
            f'<div class="bar-track"><div class="bar-fill" style="width:{pct:.1f}%; background:{color};"></div></div>'
            f'<div class="bar-value" style="color:{color};">{value_fmt.format(value)}</div>'
            f'</div>'
        )
    st.markdown("".join(rows), unsafe_allow_html=True)


def _delta(key: str, current: int):
    """Track the previous value of a KPI across fragment reruns so cards
    can show movement since the last 2s refresh, not just a static number."""
    prev = st.session_state.get(key)
    st.session_state[key] = current
    if prev is None:
        return None
    return current - prev


def render_kpi_cards(events: pd.DataFrame, alerts: pd.DataFrame) -> None:
    """Ring-card KPI row: each ring is a real ratio - Events Streamed is the
    full baseline ring, and the other three show what share of that
    baseline they represent (alerts, critical alerts, and users currently
    flagged as of their most recent event)."""
    total_events = len(events)
    total_alerts = len(alerts)
    critical_count = int((events["risk_band"] == "Critical").sum())

    # "Alerted Users" = users flagged at least once in their last
    # RECENT_WINDOW events, not "ever flagged across their whole history."
    # The latter climbs toward 100% over a long-running stream even at a
    # healthy per-event alert rate (birthday-paradox effect: low per-event
    # risk compounds across many events per user). Using just the single
    # latest event fixes that but flickers on every 2s refresh; a small
    # window keeps it a "recent" snapshot without the flicker. load_events()
    # already returns rows ordered by stream_id DESC, and groupby preserves
    # that order within each group, so .head(RECENT_WINDOW) per user_id is
    # each user's N most recent events.
    recent_per_user = events.groupby("user_id").head(RECENT_WINDOW)
    users_count = recent_per_user.loc[recent_per_user["predicted_anomaly"] == 1, "user_id"].nunique()
    total_users = events["user_id"].nunique()

    raw_values = {"events": total_events, "alerts": total_alerts, "critical": critical_count, "users": users_count}
    ring_pcts = {
        "events": 100,
        "alerts": _pct(total_alerts, total_events),
        "critical": _pct(critical_count, total_events),
        "users": _pct(users_count, total_users),
    }
    captions = {
        "events": "of the live stream",
        "alerts": f"{ring_pcts['alerts']}% of all events",
        "critical": f"{ring_pcts['critical']}% of all events",
        "users": f"{ring_pcts['users']}% flagged in last {RECENT_WINDOW} events, of {total_users:,} seen",
    }
    cards = [
        ("📡", "Events Streamed", "events"),
        ("🚨", "Live Alerts", "alerts"),
        ("🔥", "Critical Alerts", "critical"),
        ("👤", "Alerted Users", "users"),
    ]
    cols = st.columns(4)
    for col, (icon, label, key) in zip(cols, cards):
        value = raw_values[key]
        color = KPI_ACCENTS[key]
        delta = _delta(f"kpi_prev_{key}", value)
        delta_html = ""
        if delta is not None:
            if delta > 0:
                delta_html = f'<div class="kpi-delta up">+{delta:,} since last refresh</div>'
            else:
                delta_html = '<div class="kpi-delta">no change</div>'
        with col:
            st.markdown(
                _ring_card_html(
                    icon, label, f"{value:,}", _abbrev(value), ring_pcts[key], color, captions[key], delta_html
                ),
                unsafe_allow_html=True,
            )


def apply_filters(df: pd.DataFrame, risk_bands, event_types, user_query: str) -> pd.DataFrame:
    filtered = df
    if risk_bands:
        filtered = filtered[filtered["risk_band"].isin(risk_bands)]
    if event_types:
        filtered = filtered[filtered["event_type"].isin(event_types)]
    if user_query:
        filtered = filtered[filtered["user_id"].str.contains(user_query, case=False, na=False)]
    return filtered


# Mirrors the exact weights in live_ueba_engine.score_event()'s `signals`
# dict. Kept here (not imported) so the dashboard stays a pure presentation
# layer with no dependency on the engine's internals beyond the columns it
# persists - same reasoning as the pure-CSS chart approach elsewhere in
# this file.
SIGNAL_WEIGHTS = {
    "Model signal": 0.30,
    "Off-hours login": 0.22,
    "Data spike": 0.20,
    "Rapid repeat": 0.15,
    "New country": 0.09,
    "Weekend deviation": 0.04,
}


def compute_signal_components(df: pd.DataFrame) -> pd.DataFrame:
    """Reconstruct each of the 6 weighted signal contributions per event from
    persisted columns, mirroring score_event()'s math exactly. Model signal
    needs if_scaled, which older databases (pre-fix) won't have - falls back
    to 0 for those so the panel degrades gracefully instead of erroring."""
    if df.empty:
        return pd.DataFrame(columns=list(SIGNAL_WEIGHTS))
    out = pd.DataFrame(index=df.index)
    if_scaled = df["if_scaled"] if "if_scaled" in df.columns else 0.0
    out["Model signal"] = if_scaled * SIGNAL_WEIGHTS["Model signal"]
    out["Off-hours login"] = (df["hour_z"].abs() / 4.0).clip(upper=1) * SIGNAL_WEIGHTS["Off-hours login"]
    out["Data spike"] = (df["vol_z"].clip(lower=0) / 4.0).clip(upper=1) * SIGNAL_WEIGHTS["Data spike"]
    out["Rapid repeat"] = ((-df["gap_z"]).clip(lower=0) / 4.0).clip(upper=1) * SIGNAL_WEIGHTS["Rapid repeat"]
    out["New country"] = df["is_new_country"].astype(float) * SIGNAL_WEIGHTS["New country"]
    out["Weekend deviation"] = df["weekend_deviation"].clip(upper=1) * SIGNAL_WEIGHTS["Weekend deviation"]
    return out


def render_user_drilldown(events: pd.DataFrame) -> None:
    with st.container(border=True):
        st.subheader(" User Drill-Down")
        user_ids = sorted(events["user_id"].unique())
        if not user_ids:
            st.write("No users in the stream yet.")
            return

        # Default to whoever currently has the most alerts, so the panel
        # opens on something interesting rather than an arbitrary user.
        alert_counts = events[events["predicted_anomaly"] == 1]["user_id"].value_counts()
        default_user = alert_counts.idxmax() if not alert_counts.empty else user_ids[0]
        default_index = user_ids.index(default_user) if default_user in user_ids else 0

        selected_user = st.selectbox(
            "🧑‍💻 Select a user to inspect",
            user_ids,
            index=default_index,
            key="drilldown_user_select",
        )

        user_events = events[events["user_id"] == selected_user].sort_values("timestamp")
        user_alerts = user_events[user_events["predicted_anomaly"] == 1]

        render_stat_cards(user_events, user_alerts)

        left, right = st.columns(2)
        with left:
            st.markdown("**⏱️ Activity by hour of day** (this user's own historical pattern)")
            hourly = (
                user_events["timestamp"].dt.hour
                .value_counts()
                .reindex(range(24), fill_value=0)
                .sort_index()
            )
            render_altair(hour_of_day_chart(hourly))
            if not user_alerts.empty:
                last_alert = user_alerts.sort_values("timestamp").iloc[-1]
                last_hour = int(last_alert["timestamp"].hour)
                hour_count = int(hourly.get(last_hour, 0))
                avg_hourly = float(hourly.mean())
                st.caption(
                    f"Most recent alert fired at {last_hour:02d}:00. This user has "
                    f"{hour_count} total events historically in that hour, versus an "
                    f"average of {avg_hourly:.1f} events/hour across their full history."
                )
        with right:
            st.markdown("**📉 Risk score over time**")
            render_altair(risk_over_time_chart(user_events))

        st.markdown("**🧬 Signal Breakdown** (avg. weighted contribution to this user's risk score)")
        breakdown_source = user_alerts if not user_alerts.empty else user_events
        components = compute_signal_components(breakdown_source)
        if components.empty:
            st.write("Not enough data yet to break down signals for this user.")
        else:
            avg_components = components.mean().sort_values(ascending=False)
            bar_items = [(name, float(val), SIGNAL_BAR_COLOR) for name, val in avg_components.items()]
            # unit_max=0.30 (the highest single weight, Model signal) rather
            # than the tallest bar here, so bars stay comparable across
            # different users/selections instead of each rescaling to its
            # own max and losing that comparability.
            render_horizontal_bars(bar_items, unit_max=0.30, value_fmt="{:.3f}")
            if user_alerts.empty:
                st.caption("No alerts yet for this user - showing average composition across all their events instead.")
            if "if_scaled" not in breakdown_source.columns:
                st.caption("Model signal reads as 0 until live_ueba.db is rebuilt with the updated engine (rerun bootstrap_realtime_ueba.py).")

        with st.expander(f"📜 Full event history for {selected_user} ({len(user_events)} events)"):
            render_event_log_table(user_events, max_rows=len(user_events), height=420)


# ---------------------------------------------------------------------------
# Main live view
# ---------------------------------------------------------------------------


@st.fragment(run_every="2s")
def live_view() -> None:
    events = load_events()
    if events.empty:
        st.info("The model is ready. Start the event generator to see incoming events here.", icon="🛰️")
        return

    alerts = events[events["predicted_anomaly"] == 1]

    render_kpi_cards(events, alerts)

    st.caption(
        "Auto-refreshes every 2 seconds. The simulated event clock advances 12 minutes per "
        "arriving event so behavioral patterns appear during a short demo."
    )

    # --- Visual summary row: two chart panels instead of a third table -----
    chart_left, chart_right = st.columns(2)
    with chart_left:
        with st.container(border=True):
            st.subheader("📊 Risk Band Distribution")
            band_counts = events["risk_band"].value_counts()
            items = [
                (band, int(band_counts.get(band, 0)), RISK_COLORS[band]["fg"])
                for band in RISK_ORDER
            ]
            render_horizontal_bars(items)
    with chart_right:
        with st.container(border=True):
            st.subheader("⚡ What's Triggering Alerts")
            if alerts.empty:
                st.write("No alerts yet.")
            else:
                signal_counts = alerts["dominant_signal"].value_counts().head(6)
                items = [(sig, int(cnt), SIGNAL_BAR_COLOR) for sig, cnt in signal_counts.items()]
                render_horizontal_bars(items)

    # --- Filters (apply only to the two event-log tables below, not KPIs) --
    with st.container(border=True):
        st.subheader("🔍 Filter Event Tables")
        f1, f2, f3 = st.columns(3)
        risk_filter = f1.multiselect("🎚️ Risk band", RISK_ORDER, key="filter_risk_band")
        event_type_options = sorted(events["event_type"].unique())
        event_type_filter = f2.multiselect("🗂️ Event type", event_type_options, key="filter_event_type")
        user_query = f3.text_input("🔎 User ID contains", placeholder="e.g. user_231", key="filter_user_search")

    filtered_events = apply_filters(events, risk_filter, event_type_filter, user_query)
    filtered_alerts = apply_filters(alerts, risk_filter, event_type_filter, user_query)

    # --- Event log tables ---------------------------------------------------
    left, right = st.columns([1.45, 1])
    with left:
        st.markdown('<div class="panel-eyebrow">Live feed \u00b7 arrival order</div>', unsafe_allow_html=True)
        with st.container(border=True):
            st.subheader("📡 Event Stream")
            render_event_log_table(filtered_events, max_rows=100, height=350)
    with right:
        st.markdown('<div class="panel-eyebrow">Crossed the alert threshold</div>', unsafe_allow_html=True)
        with st.container(border=True):
            st.subheader("🚨 Current Alerts")
            render_event_log_table(filtered_alerts, max_rows=30, height=350)

    # --- Riskiest users: chart first, table tucked into an expander --------
    with st.container(border=True):
        st.subheader("🏆 Riskiest Users in the Live Stream")
        users = (
            events.groupby("user_id")
            .agg(alerts=("predicted_anomaly", "sum"), max_risk=("risk_score", "max"), latest_signal=("dominant_signal", "first"))
            .sort_values(["alerts", "max_risk"], ascending=False)
            .head(12)
            .reset_index()
        )
        top_users = users.head(8)
        items = [(row.user_id, float(row.max_risk), KPI_ACCENTS["critical"]) for row in top_users.itertuples()]
        render_horizontal_bars(items, unit_max=100.0, value_fmt="{:.1f}")
        with st.expander("🗂️ Full detail table (alert counts, latest signal)"):
            render_users_log_table(users)

    # --- User drill-down -----------------------------------------------------
    render_user_drilldown(events)

    # --- Trend: events vs alerts over time ----------------------------------
    with st.container(border=True):
        st.subheader("📈 Alert Rate Over Time")
        by_day = events.set_index("timestamp").sort_index()
        daily = pd.DataFrame({
            "events": by_day["predicted_anomaly"].resample("D").size(),
            "alerts": by_day["predicted_anomaly"].resample("D").sum(),
        }).fillna(0)
        render_altair(alert_rate_chart(daily))

    with st.expander("💡 How to explain this live dashboard"):
        st.write(
            "Each arriving event is scored using the already-trained Isolation Forest and the same hybrid score as the offline notebook. "
            "The decision is compared with the validation-chosen threshold. In a real system, the true anomaly label is not known at the moment of arrival, so it is intentionally not displayed here."
        )
        st.write(
            "Risk Band Distribution and What's Triggering Alerts summarize the same underlying data as the tables below them - "
            "useful for a five-second glance before drilling into individual events. The User Drill-Down panel lets you inspect "
            "any single user's full history and hour-of-day pattern without leaving the dashboard."
        )


def main() -> None:
    if "theme_mode" not in st.session_state:
        st.session_state["theme_mode"] = "dark"
    mode = st.session_state["theme_mode"]
    st.markdown(build_custom_css(mode), unsafe_allow_html=True)

    # Theme toggle kept, sun/moon glyphs removed - just the switch and its
    # own "Light mode" label now.
    header_left, header_right = st.columns([6, 2])
    with header_right:
        light_on = st.toggle(
            "Light mode", value=(mode == "light"), key="theme_mode_toggle"
        )
    new_mode = "light" if light_on else "dark"
    if new_mode != mode:
        st.session_state["theme_mode"] = new_mode
        # Full rerun (not just the fragment) so the CSS injected above and
        # every chart color picked up in this same script run reflect the
        # new mode immediately, instead of lagging a cycle behind.
        st.rerun()

    with header_left:
        st.markdown(
            '<span class="live-dot"></span>'
            f'<span style="font-size:0.75rem; letter-spacing:0.08em; text-transform:uppercase; color:{THEMES[mode]["text_muted"]};">Live</span>',
            unsafe_allow_html=True,
        )
    st.title("🛡️ Live Synthetic UEBA Monitor")
    st.caption("Streaming simulation: event generator -> live feature calculation -> trained model -> SQLite event store -> dashboard.")
    if not DB_PATH.exists():
        st.error("Run bootstrap_realtime_ueba.py once first. See LIVE_UEBA_README.md for the commands.", icon="⚠️")
        return
    metadata = get_metadata()
    st.info(
        f"Model ready | validation threshold: {float(metadata.get('threshold', 0)):.4f} | "
        f"Isolation Forest contamination: {float(metadata.get('contamination', 0)):.2f}",
        icon="🧠",
    )
    live_view()


if __name__ == "__main__":
    main()