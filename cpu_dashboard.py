"""
CPU Health Monitor — Streamlit Dashboard
-----------------------------------------
Real-time CPU telemetry + AI anomaly detection.

Install deps:
    pip install streamlit pandas plotly scikit-learn joblib

Run:
    streamlit run cpu_dashboard.py
"""

import streamlit as st
import sqlite3
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from pathlib import Path
from datetime import datetime
import time
import joblib

# ─── CONFIG ──────────────────────────────────────────────────────────────────
DB_PATH = "cpu_telemetry.db"
MODEL_PATH = "cpu_anomaly_model.pkl"
SCALER_PATH = "cpu_scaler.pkl"
REFRESH_SECONDS = 10   # how often the dashboard auto-refreshes
ROLLING_WINDOW = 5

FEATURES = [
    "cpu_percent", "cpu_freq_mhz", "memory_percent", "memory_used_mb",
    "disk_read_mb", "disk_write_mb", "net_sent_mb", "net_recv_mb",
    "process_count", "cpu_percent_rolling_mean_5",
    "cpu_percent_rolling_std_5", "memory_percent_rolling_mean_5",
]

# ─── PAGE CONFIG ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="CPU Health Monitor",
    page_icon="🖥️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── CUSTOM CSS ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* Dark industrial theme */
    .stApp { background-color: #070b14; }
    .block-container { padding-top: 1.5rem; }

    /* Metric cards */
    [data-testid="metric-container"] {
        background: rgba(255,255,255,0.03);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 10px;
        padding: 16px 20px;
    }
    [data-testid="metric-container"] label { color: #64748b !important; font-size: 12px !important; }
    [data-testid="metric-container"] [data-testid="stMetricValue"] { color: #e2e8f0 !important; }

    /* Risk badges */
    .risk-high   { background:#ef444420; border:1px solid #ef444455; border-radius:8px; padding:12px 18px; color:#ef4444; font-weight:700; font-family:monospace; }
    .risk-medium { background:#f59e0b20; border:1px solid #f59e0b55; border-radius:8px; padding:12px 18px; color:#f59e0b; font-weight:700; font-family:monospace; }
    .risk-low    { background:#22c55e20; border:1px solid #22c55e55; border-radius:8px; padding:12px 18px; color:#22c55e; font-weight:700; font-family:monospace; }

    /* Alert rows */
    .alert-row { background:rgba(239,68,68,0.05); border:1px solid rgba(239,68,68,0.2); border-radius:6px; padding:8px 14px; margin:4px 0; font-family:monospace; font-size:13px; color:#fca5a5; }

    /* Section headers */
    .section-label { color:#475569; font-size:11px; letter-spacing:0.1em; text-transform:uppercase; font-family:monospace; margin-bottom:8px; }

    /* Sidebar */
    [data-testid="stSidebar"] { background:#0d1521; border-right:1px solid rgba(255,255,255,0.05); }
</style>
""", unsafe_allow_html=True)

# ─── DATA HELPERS ────────────────────────────────────────────────────────────

@st.cache_resource
def load_model():
    """Load trained model + scaler if they exist."""
    if Path(MODEL_PATH).exists() and Path(SCALER_PATH).exists():
        clf = joblib.load(MODEL_PATH)
        scaler = joblib.load(SCALER_PATH)
        return clf, scaler
    return None, None


def load_data(limit: int = 200, hostname: str = "ALL") -> pd.DataFrame:
    """Pull latest N rows from SQLite, optionally filtered by hostname."""
    if not Path(DB_PATH).exists():
        return pd.DataFrame()
    conn = sqlite3.connect(DB_PATH)
    if hostname == "ALL":
        df = pd.read_sql(
            f"SELECT * FROM cpu_telemetry ORDER BY timestamp DESC LIMIT {limit}",
            conn
        )
    else:
        df = pd.read_sql(
            f"SELECT * FROM cpu_telemetry WHERE hostname=? ORDER BY timestamp DESC LIMIT {limit}",
            conn, params=(hostname,)
        )
    conn.close()
    if df.empty:
        return df
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)
    return df


def load_fleet_summary() -> pd.DataFrame:
    """Load one summary row per PC for the fleet overview table."""
    if not Path(DB_PATH).exists():
        return pd.DataFrame()
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql("""
        SELECT
            hostname,
            MAX(role) as role,
            MAX(location) as location,
            MAX(health_profile) as health_profile,
            COUNT(*) as readings,
            ROUND(AVG(cpu_percent), 1) as avg_cpu,
            ROUND(MAX(cpu_percent), 1) as max_cpu,
            ROUND(AVG(memory_percent), 1) as avg_mem,
            MAX(timestamp) as last_seen
        FROM cpu_telemetry
        GROUP BY hostname
        ORDER BY avg_cpu DESC
    """, conn)
    conn.close()
    return df


def get_hostnames() -> list:
    if not Path(DB_PATH).exists():
        return []
    conn = sqlite3.connect(DB_PATH)
    rows = pd.read_sql("SELECT DISTINCT hostname FROM cpu_telemetry ORDER BY hostname", conn)
    conn.close()
    return rows["hostname"].tolist()



def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["cpu_percent_rolling_mean_5"] = df["cpu_percent"].rolling(ROLLING_WINDOW, min_periods=1).mean()
    df["cpu_percent_rolling_std_5"]  = df["cpu_percent"].rolling(ROLLING_WINDOW, min_periods=1).std().fillna(0)
    df["memory_percent_rolling_mean_5"] = df["memory_percent"].rolling(ROLLING_WINDOW, min_periods=1).mean()
    df = df.fillna(df.median(numeric_only=True))
    return df


def predict_risk(df: pd.DataFrame, clf, scaler) -> pd.DataFrame:
    feats = [f for f in FEATURES if f in df.columns]
    X = scaler.transform(df[feats].values)
    proba = clf.predict_proba(X)[:, 1]
    df = df.copy()
    df["risk_score"] = proba
    df["risk_level"] = pd.cut(proba, bins=[0, 0.3, 0.6, 1.0], labels=["LOW", "MEDIUM", "HIGH"])
    return df


def simulate_risk(df: pd.DataFrame) -> pd.DataFrame:
    """Fallback if model not trained yet — rule-based risk estimate."""
    df = df.copy()
    score = (
        (df["cpu_percent"] / 100) * 0.5 +
        (df["memory_percent"] / 100) * 0.3 +
        (df["cpu_percent_rolling_std_5"] / 30).clip(0, 1) * 0.2
    ).clip(0, 1)
    df["risk_score"] = score
    df["risk_level"] = pd.cut(score, bins=[0, 0.3, 0.6, 1.0], labels=["LOW", "MEDIUM", "HIGH"])
    return df


def get_risk_style(level: str):
    return {
        "HIGH":   ("🔴", "risk-high",   "#ef4444"),
        "MEDIUM": ("🟡", "risk-medium", "#f59e0b"),
        "LOW":    ("🟢", "risk-low",    "#22c55e"),
    }.get(str(level), ("⚪", "risk-low", "#94a3b8"))


# ─── CHARTS ──────────────────────────────────────────────────────────────────

CHART_THEME = dict(
    plot_bgcolor="#0d1521",
    paper_bgcolor="rgba(0,0,0,0)",
    font_color="#94a3b8",
    xaxis=dict(gridcolor="#1e293b", showgrid=True, tickfont_color="#475569"),
    yaxis=dict(gridcolor="#1e293b", showgrid=True, tickfont_color="#475569"),
    margin=dict(l=0, r=0, t=10, b=0),
)


def chart_cpu(df):
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df["timestamp"], y=df["cpu_percent"],
        fill="tozeroy", fillcolor="rgba(59,130,246,0.12)",
        line=dict(color="#3b82f6", width=2),
        name="CPU %"
    ))
    fig.add_hline(y=80, line_dash="dash", line_color="rgba(239,68,68,0.4)", annotation_text="80% threshold")
    fig.update_layout(**CHART_THEME, height=220, showlegend=False, yaxis_range=[0, 105])
    return fig


def chart_memory(df):
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df["timestamp"], y=df["memory_percent"],
        fill="tozeroy", fillcolor="rgba(168,85,247,0.12)",
        line=dict(color="#a855f7", width=2),
        name="Memory %"
    ))
    fig.update_layout(**CHART_THEME, height=220, showlegend=False, yaxis_range=[0, 105])
    return fig


def chart_risk(df):
    colors = df["risk_level"].astype(str).map({"LOW": "#22c55e", "MEDIUM": "#f59e0b", "HIGH": "#ef4444", "nan": "#94a3b8"}).fillna("#94a3b8")
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df["timestamp"], y=df["risk_score"],
        fill="tozeroy", fillcolor="rgba(245,158,11,0.10)",
        line=dict(color="#f59e0b", width=2),
        name="Risk"
    ))
    fig.add_hline(y=0.6, line_dash="dash", line_color="rgba(239,68,68,0.4)",  annotation_text="High risk")
    fig.add_hline(y=0.3, line_dash="dot",  line_color="rgba(245,158,11,0.3)", annotation_text="Medium risk")
    fig.update_layout(**CHART_THEME, height=220, showlegend=False, yaxis_range=[0, 1])
    return fig


def chart_scatter(df):
    fig = px.scatter(
        df, x="cpu_percent", y="memory_percent",
        color="risk_level",
        color_discrete_map={"LOW": "#22c55e", "MEDIUM": "#f59e0b", "HIGH": "#ef4444"},
        opacity=0.7,
        labels={"cpu_percent": "CPU %", "memory_percent": "Memory %"},
    )
    fig.update_layout(**CHART_THEME, height=260, legend=dict(font_color="#94a3b8"))
    return fig


# ─── SIDEBAR ─────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("### 🖥️ CPU Health Monitor")
    st.markdown("---")

    # Hostname selector
    hostnames = get_hostnames()
    if hostnames:
        host_options = ["ALL"] + hostnames
        selected_host = st.selectbox("Select PC / Host", host_options)
    else:
        selected_host = "ALL"

    st.markdown("---")
    auto_refresh = st.toggle("Auto Refresh", value=True)
    refresh_rate = st.slider("Refresh every (seconds)", 5, 60, REFRESH_SECONDS)
    rows_to_show = st.slider("Data points to display", 50, 500, 200, step=50)

    st.markdown("---")
    st.markdown("**Model Status**")
    clf, scaler = load_model()
    if clf:
        st.success("✅ Model loaded")
    else:
        st.warning("⚠️ No model found\nUsing rule-based scoring\n\nRun: `python cpu_predictor.py`")

    st.markdown("---")
    st.markdown("**Simulate 200 PC fleet:**")
    st.code("python cpu_predictor.py --fleet", language="bash")
    st.markdown("**Collect real data:**")
    st.code("python cpu_collector.py", language="bash")

    st.markdown("---")
    st.caption(f"DB: `{DB_PATH}`")
    st.caption(f"Last refresh: {datetime.now().strftime('%H:%M:%S')}")


# ─── MAIN LAYOUT ─────────────────────────────────────────────────────────────

st.markdown("## 🖥️ CPU Predictive Maintenance Dashboard")
st.markdown('<p class="section-label">AI-powered anomaly detection · 200-PC fleet monitor</p>', unsafe_allow_html=True)

tab1, tab2 = st.tabs(["🌐 Fleet Overview", "🔍 Single PC Detail"])

# ─── TAB 1: FLEET OVERVIEW ───────────────────────────────────────────────────
with tab1:
    fleet = load_fleet_summary()

    if fleet.empty:
        st.error("No data found. Run: `python cpu_predictor.py --fleet`")
        st.stop()

    # Fleet-level KPIs
    total_pcs = len(fleet)
    critical_pcs = len(fleet[fleet["avg_cpu"] >= 80])
    warning_pcs  = len(fleet[(fleet["avg_cpu"] >= 60) & (fleet["avg_cpu"] < 80)])
    healthy_pcs  = len(fleet[fleet["avg_cpu"] < 60])

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total PCs",      total_pcs)
    k2.metric("🔴 Critical",    critical_pcs, delta=f"{critical_pcs/total_pcs*100:.0f}% of fleet")
    k3.metric("🟡 Warning",     warning_pcs)
    k4.metric("🟢 Healthy",     healthy_pcs)

    st.markdown("<br>", unsafe_allow_html=True)

    # Fleet CPU distribution chart
    col_bar, col_pie = st.columns([2, 1])

    with col_bar:
        st.markdown('<p class="section-label">Average CPU % by PC (Top 50 highest)</p>', unsafe_allow_html=True)
        top50 = fleet.head(50)
        bar_colors = top50["avg_cpu"].apply(
            lambda x: "#ef4444" if x >= 80 else "#f59e0b" if x >= 60 else "#22c55e"
        )
        fig_bar = go.Figure(go.Bar(
            x=top50["hostname"], y=top50["avg_cpu"],
            marker_color=bar_colors.tolist(),
            hovertemplate="<b>%{x}</b><br>Avg CPU: %{y}%<extra></extra>"
        ))
        fig_bar.update_layout(**CHART_THEME, height=280, showlegend=False,
                              xaxis_tickangle=-45, xaxis_tickfont_size=9)
        st.plotly_chart(fig_bar, use_container_width=True)

    with col_pie:
        st.markdown('<p class="section-label">Fleet Health Distribution</p>', unsafe_allow_html=True)
        pie_labels = ["🟢 Healthy", "🟡 Warning", "🔴 Critical"]
        pie_values = [healthy_pcs, warning_pcs, critical_pcs]
        fig_pie = go.Figure(go.Pie(
            labels=pie_labels, values=pie_values,
            marker_colors=["#22c55e", "#f59e0b", "#ef4444"],
            hole=0.5, textfont_size=12,
        ))
        fig_pie.update_layout(**CHART_THEME, height=280, showlegend=True,
                              legend=dict(font_color="#94a3b8", orientation="h", y=-0.1))
        st.plotly_chart(fig_pie, use_container_width=True)

    # Role breakdown
    if "role" in fleet.columns:
        st.markdown('<p class="section-label">Average CPU % by Role</p>', unsafe_allow_html=True)
        role_summary = fleet.groupby("role")["avg_cpu"].mean().reset_index().sort_values("avg_cpu", ascending=False)
        fig_role = go.Figure(go.Bar(
            x=role_summary["role"], y=role_summary["avg_cpu"],
            marker_color="#3b82f6",
            hovertemplate="<b>%{x}</b><br>Avg CPU: %{y:.1f}%<extra></extra>"
        ))
        fig_role.update_layout(**CHART_THEME, height=220, showlegend=False)
        st.plotly_chart(fig_role, use_container_width=True)

    # Full fleet table
    st.markdown('<p class="section-label">Full Fleet Status Table</p>', unsafe_allow_html=True)

    def color_cpu(val):
        if val >= 80: return "color: #ef4444; font-weight: bold"
        if val >= 60: return "color: #f59e0b"
        return "color: #22c55e"

    st.dataframe(
        fleet.style.applymap(color_cpu, subset=["avg_cpu", "max_cpu"]),
        use_container_width=True,
        height=400,
    )

# ─── TAB 2: SINGLE PC DETAIL ─────────────────────────────────────────────────
with tab2:
    df_raw = load_data(rows_to_show, selected_host)

    if df_raw.empty:
        st.warning(f"No data for **{selected_host}**. Select a different PC from the sidebar.")
        st.stop()

    df = engineer_features(df_raw)

    if clf and scaler:
        df = predict_risk(df, clf, scaler)
    else:
        df = simulate_risk(df)

    latest = df.iloc[-1]
    risk_icon, risk_class, risk_color = get_risk_style(latest["risk_level"])

    # Host info banner
    host_label = selected_host if selected_host != "ALL" else "Fleet Average"
    info_cols = st.columns([2, 1, 1, 1])
    info_cols[0].markdown(
        f'<div class="{risk_class}">{risk_icon} <b>{host_label}</b> — RISK: {latest["risk_level"]} ({latest["risk_score"]:.1%})</div>',
        unsafe_allow_html=True
    )
    if "role" in latest and pd.notna(latest.get("role")):
        info_cols[1].metric("Role", latest.get("role", "—"))
    if "location" in latest and pd.notna(latest.get("location")):
        info_cols[2].metric("Location", latest.get("location", "—"))
    if "health_profile" in latest and pd.notna(latest.get("health_profile")):
        info_cols[3].metric("Profile", latest.get("health_profile", "—"))

    st.markdown("<br>", unsafe_allow_html=True)

    # Metric cards
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("CPU Usage", f"{latest['cpu_percent']:.1f}%",
              delta=f"{latest['cpu_percent'] - df.iloc[-2]['cpu_percent']:+.1f}%" if len(df) > 1 else None)
    c2.metric("Memory", f"{latest['memory_percent']:.1f}%",
              delta=f"{latest['memory_percent'] - df.iloc[-2]['memory_percent']:+.1f}%" if len(df) > 1 else None)
    c3.metric("CPU Freq", f"{latest['cpu_freq_mhz']:.0f} MHz" if latest.get('cpu_freq_mhz') else "N/A")
    c4.metric("Processes", f"{int(latest['process_count'])}")
    c5.metric("Readings", f"{len(df)}")

    st.markdown("<br>", unsafe_allow_html=True)

    st.markdown('<p class="section-label">CPU Usage Over Time</p>', unsafe_allow_html=True)
    st.plotly_chart(chart_cpu(df), use_container_width=True)

    col_mem, col_risk_chart = st.columns(2)
    with col_mem:
        st.markdown('<p class="section-label">Memory Usage</p>', unsafe_allow_html=True)
        st.plotly_chart(chart_memory(df), use_container_width=True)
    with col_risk_chart:
        st.markdown('<p class="section-label">Anomaly Risk Score</p>', unsafe_allow_html=True)
        st.plotly_chart(chart_risk(df), use_container_width=True)

    col_scatter, col_alerts = st.columns([1, 1])
    with col_scatter:
        st.markdown('<p class="section-label">CPU vs Memory · Risk Clusters</p>', unsafe_allow_html=True)
        st.plotly_chart(chart_scatter(df), use_container_width=True)

    with col_alerts:
        st.markdown('<p class="section-label">High Risk Events</p>', unsafe_allow_html=True)
        high_risk = df[df["risk_level"] == "HIGH"].sort_values("timestamp", ascending=False).head(10)
        if high_risk.empty:
            st.markdown('<p style="color:#334155; font-family:monospace; font-size:13px;">✅ No high risk events detected</p>', unsafe_allow_html=True)
        else:
            for _, row in high_risk.iterrows():
                ts = pd.to_datetime(row["timestamp"]).strftime("%H:%M:%S")
                st.markdown(
                    f'<div class="alert-row">⚠ {ts} — CPU {row["cpu_percent"]:.1f}% | '
                    f'MEM {row["memory_percent"]:.1f}% | Risk {row["risk_score"]:.1%}</div>',
                    unsafe_allow_html=True
                )

    with st.expander("📋 Raw Telemetry Data"):
        display_cols = ["timestamp", "cpu_percent", "memory_percent", "cpu_freq_mhz",
                        "process_count", "disk_read_mb", "disk_write_mb", "risk_score", "risk_level"]
        display_cols = [c for c in display_cols if c in df.columns]
        st.dataframe(df[display_cols].sort_values("timestamp", ascending=False).head(50), use_container_width=True)

# ─── AUTO REFRESH ─────────────────────────────────────────────────────────────
if auto_refresh:
    time.sleep(refresh_rate)
    st.rerun()
