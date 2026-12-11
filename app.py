"""
Phase 4: FiberPulse Live Operations & Evaluation Dashboard (Streamlit + Plotly).

Run with:
    python run.py
or:
    streamlit run app.py
"""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Dict, Optional, Tuple

import networkx as nx
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

import config
from detector import DetectionOutput, run_detection_pipeline
from evaluate import RESULTS_JSON_PATH
from simulator import (
    ScenarioResult,
    build_pon_topology,
    get_branch_onts,
    list_branches,
    simulate_scenario,
)


st.set_page_config(
    page_title="FiberPulse | PON Virtual Fiber Sensing",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ---------------------------------------------------------------------------
# Design Tokens (Dark Theme, WCAG AA contrast)
# ---------------------------------------------------------------------------
BG_MAIN = "#0B0F14"
BG_CARD = "#121923"
ACCENT_CYAN = "#22D3EE"
STATUS_GREEN = "#34D399"
STATUS_AMBER = "#FBBF24"
STATUS_RED = "#F87171"
TEXT_PRIMARY = "#F1F5F9"
TEXT_MUTED = "#94A3B8"
BORDER_SUBTLE = "rgba(148, 163, 184, 0.18)"


def inject_custom_css() -> None:
    """Apply dark theme, Inter/JetBrains Mono fonts, cards, and subtle animations."""
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;600;700&display=swap');

        html, body, [class*="css"], .stApp {{
            background-color: {BG_MAIN};
            color: {TEXT_PRIMARY};
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        }}

        header[data-testid="stHeader"] {{
            background: rgba(11, 15, 20, 0.88);
            backdrop-filter: blur(6px);
        }}

        .block-container, [data-testid="stMainBlockContainer"] {{
            padding-top: 3.85rem;
            padding-bottom: 2rem;
            max-width: 1440px;
        }}

        div[data-testid="stPlotlyChart"] {{
            background: {BG_CARD};
            border: 1px solid {BORDER_SUBTLE};
            border-radius: 12px;
            padding: 0.45rem 0.55rem;
            overflow: hidden;
        }}

        /* Compact one-line status strip above replay controls */
        .status-strip {{
            background: {BG_CARD};
            border: 1px solid {BORDER_SUBTLE};
            border-radius: 10px;
            padding: 0.5rem 0.9rem;
            margin: 0.45rem 0 0.65rem 0;
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 0.65rem;
            font-size: 0.85rem;
            color: {TEXT_MUTED};
        }}

        /* Simulated data banner */
        .sim-banner {{
            background: rgba(34, 211, 238, 0.10);
            border: 1px solid rgba(34, 211, 238, 0.35);
            border-radius: 10px;
            padding: 0.55rem 1rem;
            margin-bottom: 1rem;
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 0.5rem;
            font-size: 0.88rem;
            color: {TEXT_PRIMARY};
        }}
        .sim-pill {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.75rem;
            font-weight: 700;
            letter-spacing: 0.06em;
            color: {BG_MAIN};
            background: {ACCENT_CYAN};
            padding: 0.2rem 0.55rem;
            border-radius: 999px;
            margin-right: 0.6rem;
        }}

        /* KPI cards */
        .kpi-card {{
            background: {BG_CARD};
            border: 1px solid {BORDER_SUBTLE};
            border-radius: 12px;
            padding: 1rem 1.15rem;
            animation: fadeSlideIn 0.35s ease-out;
        }}
        .kpi-label {{
            color: {TEXT_MUTED};
            font-size: 0.80rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            margin-bottom: 0.35rem;
        }}
        .kpi-value {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 1.85rem;
            font-weight: 700;
            line-height: 1.15;
            color: {TEXT_PRIMARY};
        }}
        .kpi-sub {{
            font-size: 0.80rem;
            color: {TEXT_MUTED};
            margin-top: 0.28rem;
        }}

        /* Panel containers */
        .fp-card {{
            background: {BG_CARD};
            border: 1px solid {BORDER_SUBTLE};
            border-radius: 12px;
            padding: 1rem 1.15rem;
            margin-bottom: 0.85rem;
            animation: fadeSlideIn 0.35s ease-out;
        }}
        .fp-alert-card {{
            background: {BG_CARD};
            border: 1px solid rgba(248, 113, 113, 0.65);
            box-shadow: 0 0 24px rgba(248, 113, 113, 0.16);
            border-radius: 12px;
            padding: 1rem 1.15rem;
            margin-bottom: 0.85rem;
            animation: gentlePulseOnce 1.15s ease-out 1;
        }}
        .fp-alert-card.is-warning {{
            border-color: rgba(251, 191, 36, 0.60);
            box-shadow: 0 0 20px rgba(251, 191, 36, 0.12);
        }}

        /* Status badges (always paired with icon + text) */
        .badge {{
            display: inline-block;
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.78rem;
            font-weight: 700;
            padding: 0.22rem 0.6rem;
            border-radius: 6px;
            margin-bottom: 0.55rem;
        }}
        .badge-green {{
            background: rgba(52, 211, 153, 0.14);
            color: {STATUS_GREEN};
            border: 1px solid rgba(52, 211, 153, 0.40);
        }}
        .badge-amber {{
            background: rgba(251, 191, 36, 0.14);
            color: {STATUS_AMBER};
            border: 1px solid rgba(251, 191, 36, 0.40);
        }}
        .badge-red {{
            background: rgba(248, 113, 113, 0.16);
            color: {STATUS_RED};
            border: 1px solid rgba(248, 113, 113, 0.50);
            animation: gentlePulseOnce 1.15s ease-out 1;
        }}

        /* Monospace numbers & JSON */
        .mono {{
            font-family: 'JetBrains Mono', monospace;
        }}
        pre, code {{
            font-family: 'JetBrains Mono', monospace !important;
        }}

        /* Primary Inject Fault CTA button */
        div.stButton > button[kind="primary"] {{
            background: linear-gradient(135deg, #EF4444, #DC2626);
            color: #FFFFFF;
            border: 1px solid rgba(248, 113, 113, 0.7);
            font-weight: 700;
            letter-spacing: 0.02em;
            border-radius: 10px;
            padding: 0.55rem 1.1rem;
            transition: transform 0.15s ease, box-shadow 0.15s ease;
        }}
        div.stButton > button[kind="primary"]:hover {{
            transform: translateY(-1px);
            box-shadow: 0 6px 18px rgba(239, 68, 68, 0.35);
        }}

        @keyframes fadeSlideIn {{
            from {{ opacity: 0; transform: translateY(6px); }}
            to {{ opacity: 1; transform: translateY(0); }}
        }}
        @keyframes gentlePulseOnce {{
            0% {{ opacity: 0.65; box-shadow: 0 0 0 0 rgba(248, 113, 113, 0.55); }}
            55% {{ opacity: 1; box-shadow: 0 0 0 10px rgba(248, 113, 113, 0.0); }}
            100% {{ opacity: 1; box-shadow: 0 0 24px rgba(248, 113, 113, 0.16); }}
        }}

        @media (max-width: 768px) {{
            .kpi-value {{ font-size: 1.45rem; }}
            .block-container {{ padding-left: 0.75rem; padding-right: 0.75rem; }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Pure Helper Functions (also unit-tested in tests/test_phase4.py)
# ---------------------------------------------------------------------------
def load_eval_results(
    path: Path = RESULTS_JSON_PATH,
) -> Tuple[Optional[Dict[str, object]], Optional[str]]:
    """Load Phase 3 evaluation results safely; return (data, error_message)."""
    if not path.exists():
        return None, "No evaluation file found (`results.json`). Run `python evaluate.py` first."
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if "summary_metrics" not in data:
            return None, "`results.json` is missing `summary_metrics`."
        return data, None
    except Exception as exc:
        return None, f"Could not read `results.json`: {exc}"


def compute_cost_comparison(
    num_branches: int,
    interrogator_unit_usd: float,
    install_per_branch_usd: float,
    annual_maint_pct: float,
    fiberpulse_server_usd: float,
    fiberpulse_annual_ops_usd: float,
    years: int = 3,
) -> Dict[str, float]:
    """Compute illustrative CapEx / OpEx comparison from explicit assumptions."""
    hw_capex = num_branches * (interrogator_unit_usd + install_per_branch_usd)
    hw_annual_opex = hw_capex * annual_maint_pct
    hw_tco = hw_capex + years * hw_annual_opex

    fp_capex = fiberpulse_server_usd
    fp_annual_opex = fiberpulse_annual_ops_usd
    fp_tco = fp_capex + years * fp_annual_opex

    savings_usd = hw_tco - fp_tco
    savings_pct = (100.0 * savings_usd / hw_tco) if hw_tco > 0 else 0.0
    return {
        "hw_capex": round(hw_capex, 2),
        "hw_tco": round(hw_tco, 2),
        "fp_capex": round(fp_capex, 2),
        "fp_tco": round(fp_tco, 2),
        "savings_usd": round(savings_usd, 2),
        "savings_pct": round(savings_pct, 1),
    }


def build_network_map_figure(
    graph: nx.DiGraph,
    telemetry_minute: pd.DataFrame,
    faulty_branch: Optional[str] = None,
    fault_label: Optional[str] = None,
) -> go.Figure:
    """
    Build the interactive Plotly PON map at a specific replay minute.
    Statuses use both color AND marker symbol so color is never the sole cue.
    """
    fig = go.Figure()

    faulty_onts = set(get_branch_onts(graph, faulty_branch)) if faulty_branch else set()

    # 1. Draw healthy fiber edges in subtle slate, and faulty branch edges in red
    norm_x, norm_y = [], []
    fault_x, fault_y = [], []

    for u, v in graph.edges():
        u_lat, u_lon = graph.nodes[u]["lat"], graph.nodes[u]["lon"]
        v_lat, v_lon = graph.nodes[v]["lat"], graph.nodes[v]["lon"]
        is_fault_edge = faulty_branch is not None and (
            v == faulty_branch or u == faulty_branch or v in faulty_onts
        )
        if is_fault_edge:
            fault_x.extend([u_lon, v_lon, None])
            fault_y.extend([u_lat, v_lat, None])
        else:
            norm_x.extend([u_lon, v_lon, None])
            norm_y.extend([u_lat, v_lat, None])

    fig.add_trace(
        go.Scatter(
            x=norm_x,
            y=norm_y,
            mode="lines",
            line=dict(color="rgba(148, 163, 184, 0.22)", width=1),
            hoverinfo="skip",
            name="Nominal Fiber Links",
            showlegend=False,
        )
    )

    if fault_x:
        # Outer red glow line + crisp inner red line
        fig.add_trace(
            go.Scatter(
                x=fault_x,
                y=fault_y,
                mode="lines",
                line=dict(color="rgba(248, 113, 113, 0.35)", width=7),
                hoverinfo="skip",
                showlegend=False,
            )
        )
        fig.add_trace(
            go.Scatter(
                x=fault_x,
                y=fault_y,
                mode="lines",
                line=dict(color=STATUS_RED, width=2.5),
                hoverinfo="skip",
                name="Faulty Branch Path",
            )
        )

    # 2. Plot ONTs grouped by health status (color + symbol)
    ont_pos = {
        n: (d["lon"], d["lat"])
        for n, d in graph.nodes(data=True)
        if d.get("node_type") == "ONT"
    }
    tm = telemetry_minute.copy()
    tm["lon"] = tm["ont_id"].map(lambda oid: ont_pos[oid][0])
    tm["lat"] = tm["ont_id"].map(lambda oid: ont_pos[oid][1])

    status_styles = [
        ("Healthy", "● Healthy", STATUS_GREEN, "circle", 6, 0.78),
        ("Degraded", "▲ Degraded", STATUS_AMBER, "triangle-up", 9, 0.95),
        ("Critical", "■ Critical", STATUS_RED, "square", 10, 1.0),
    ]
    for status_key, label, color, symbol, size, opacity in status_styles:
        sub = tm[tm["health_status"] == status_key]
        if sub.empty:
            continue
        hover_text = [
            (
                f"<b>{r.ont_id}</b> ({label})<br>"
                f"Branch: {r.branch_id} | Feeder: {r.feeder_id}<br>"
                f"Rx Power: {r.rx_power_dbm:.2f} dBm (drop {r.rx_drop_db:+.2f} dB)<br>"
                f"FEC Errors: {int(r.fec_errors)} | Reboot: {int(r.reboot_flag)}"
            )
            for r in sub.itertuples()
        ]
        fig.add_trace(
            go.Scatter(
                x=sub["lon"],
                y=sub["lat"],
                mode="markers",
                name=f"{label} ({len(sub)})",
                marker=dict(
                    color=color,
                    symbol=symbol,
                    size=size,
                    opacity=opacity,
                    line=dict(color=BG_MAIN, width=0.6),
                ),
                text=hover_text,
                hoverinfo="text",
            )
        )

    # 3. Plot splitters and OLT
    spl2_nodes = [n for n, d in graph.nodes(data=True) if d.get("node_type") == "SPL2"]
    fig.add_trace(
        go.Scatter(
            x=[graph.nodes[n]["lon"] for n in spl2_nodes],
            y=[graph.nodes[n]["lat"] for n in spl2_nodes],
            mode="markers",
            name="1:8 Branch Splitters",
            marker=dict(
                color=ACCENT_CYAN,
                symbol="diamond-open",
                size=7,
                line=dict(width=1.4, color=ACCENT_CYAN),
            ),
            text=[f"Splitter {n} ({graph.nodes[n]['feeder_id']})" for n in spl2_nodes],
            hoverinfo="text",
        )
    )

    if faulty_branch and faulty_branch in graph:
        fb_lon = graph.nodes[faulty_branch]["lon"]
        fb_lat = graph.nodes[faulty_branch]["lat"]
        status_tag = f"■ ALERT: {faulty_branch}" + (f" ({fault_label})" if fault_label else "")
        fig.add_trace(
            go.Scatter(
                x=[fb_lon],
                y=[fb_lat],
                mode="markers+text",
                name=f"Fault Point: {faulty_branch}",
                marker=dict(
                    color="rgba(248, 113, 113, 0.28)",
                    size=28,
                    symbol="circle",
                    line=dict(color=STATUS_RED, width=2.5),
                ),
                text=[status_tag],
                textposition="top center",
                textfont=dict(color=STATUS_RED, size=12, family="JetBrains Mono"),
                hovertext=f"Suspected Fault Splitter: {faulty_branch}",
                hoverinfo="text",
            )
        )

    olt_lat = graph.nodes["OLT_0"]["lat"]
    olt_lon = graph.nodes["OLT_0"]["lon"]
    fig.add_trace(
        go.Scatter(
            x=[olt_lon],
            y=[olt_lat],
            mode="markers+text",
            name="OLT Central Office",
            marker=dict(color=ACCENT_CYAN, symbol="star", size=15, line=dict(color="#FFFFFF", width=1)),
            text=["OLT_0"],
            textposition="bottom center",
            textfont=dict(color=TEXT_PRIMARY, size=11, family="JetBrains Mono"),
            hovertext="OLT_0 (Root Optical Line Terminal)",
            hoverinfo="text",
        )
    )

    fig.update_layout(
        paper_bgcolor=BG_CARD,
        plot_bgcolor=BG_MAIN,
        margin=dict(l=10, r=10, t=10, b=10),
        height=470,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.01,
            xanchor="left",
            x=0,
            font=dict(color=TEXT_PRIMARY, size=11),
            bgcolor="rgba(18, 25, 35, 0.85)",
        ),
        xaxis=dict(
            title="Longitude (Synthetic Neighborhood Grid)",
            showgrid=True,
            gridcolor="rgba(148,163,184,0.08)",
            zeroline=False,
            color=TEXT_MUTED,
        ),
        yaxis=dict(
            title="Latitude",
            showgrid=True,
            gridcolor="rgba(148,163,184,0.08)",
            zeroline=False,
            color=TEXT_MUTED,
            scaleanchor="x",
            scaleratio=1,
        ),
    )
    return fig


def build_timeseries_figure(
    telemetry: pd.DataFrame,
    focus_branch: str,
    current_minute: int,
    alert_minute: Optional[int] = None,
    fault_onset_minute: Optional[int] = None,
) -> go.Figure:
    """
    Build bottom time-series replay chart:
    Top panel: Focus branch mean Rx power vs network healthy median (dBm).
    Bottom panel: Focus branch mean FEC errors + ONT reboots.
    """
    branch_df = (
        telemetry[telemetry["branch_id"] == focus_branch]
        .groupby("minute", as_index=False)
        .agg(
            mean_rx=("rx_power_dbm", "mean"),
            mean_fec=("fec_errors", "mean"),
            reboots=("reboot_flag", "sum"),
        )
        .sort_values("minute")
    )
    network_med = (
        telemetry[telemetry["branch_id"] != focus_branch]
        .groupby("minute", as_index=False)["rx_power_dbm"]
        .median()
        .rename(columns={"rx_power_dbm": "net_median_rx"})
    )

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.10,
        row_heights=[0.65, 0.35],
        subplot_titles=(
            f"Optical Rx Power (dBm) — Branch {focus_branch} vs Rest of PON",
            f"FEC Errors & ONT Reboots — Branch {focus_branch}",
        ),
    )

    fig.add_trace(
        go.Scatter(
            x=network_med["minute"],
            y=network_med["net_median_rx"],
            mode="lines",
            name="Other Branches (Median Rx)",
            line=dict(color=STATUS_GREEN, width=1.6, dash="dot"),
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Scatter(
            x=branch_df["minute"],
            y=branch_df["mean_rx"],
            mode="lines",
            name=f"{focus_branch} Mean Rx (dBm)",
            line=dict(color=ACCENT_CYAN, width=2.6),
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Bar(
            x=branch_df["minute"],
            y=branch_df["mean_fec"],
            name="Mean FEC Errors / min",
            marker_color="rgba(251, 191, 36, 0.72)",
        ),
        row=2,
        col=1,
    )

    reboot_pts = branch_df[branch_df["reboots"] > 0]
    if not reboot_pts.empty:
        fig.add_trace(
            go.Scatter(
                x=reboot_pts["minute"],
                y=reboot_pts["mean_fec"],
                mode="markers+text",
                name="ONT Reboots",
                marker=dict(color=STATUS_RED, size=10, symbol="x"),
                text=[f"↻{int(r)}" for r in reboot_pts["reboots"]],
                textposition="top center",
                textfont=dict(color=STATUS_RED, size=10, family="JetBrains Mono"),
            ),
            row=2,
            col=1,
        )

    # Current replay cursor + Fault Onset & Detected vertical markers
    fig.add_vline(
        x=current_minute,
        line_width=2,
        line_dash="solid",
        line_color=ACCENT_CYAN,
    )
    if fault_onset_minute is not None:
        fig.add_vline(
            x=fault_onset_minute,
            line_width=1.8,
            line_dash="dot",
            line_color=STATUS_AMBER,
            annotation_text=f"Fault onset @ min {fault_onset_minute}",
            annotation_position="top left",
            annotation_font_color=STATUS_AMBER,
        )
    if alert_minute is not None:
        fig.add_vline(
            x=alert_minute,
            line_width=1.8,
            line_dash="dash",
            line_color=STATUS_RED,
            annotation_text=f"Detected @ min {alert_minute}",
            annotation_position="bottom right",
            annotation_font_color=STATUS_RED,
        )

    fig.update_layout(
        paper_bgcolor=BG_CARD,
        plot_bgcolor=BG_MAIN,
        height=385,
        margin=dict(l=16, r=16, t=64, b=16),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.14,
            xanchor="left",
            x=0,
            font=dict(color=TEXT_PRIMARY, size=11),
        ),
        font=dict(color=TEXT_PRIMARY, family="Inter"),
    )
    fig.update_yaxes(title_text="Rx (dBm)", gridcolor="rgba(148,163,184,0.08)", row=1, col=1)
    fig.update_yaxes(title_text="FEC / min", gridcolor="rgba(148,163,184,0.08)", row=2, col=1)
    fig.update_xaxes(title_text="Simulation Time (minutes, 1 sample/min)", gridcolor="rgba(148,163,184,0.08)", row=2, col=1)
    return fig


# ---------------------------------------------------------------------------
# Cached Topology & Scenario Runner
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def get_cached_topology(seed: int = config.DEFAULT_SEED) -> nx.DiGraph:
    return build_pon_topology(seed=seed, target_onts=config.TARGET_ONT_COUNT)


def run_and_store_scenario(
    event_type: str,
    target_branch: str,
    start_min: int,
    noise_std_db: float,
    seed: int,
    jump_to_minute: Optional[int] = None,
    jump_to_detected: bool = False,
) -> None:
    """Simulate a scenario, run Phase 2 detection, and store in session_state."""
    graph = get_cached_topology(config.DEFAULT_SEED)
    with st.spinner("Simulating 500-ONT telemetry & running Isolation Forest + Graph Localization..."):
        sim: ScenarioResult = simulate_scenario(
            graph=graph,
            event_type=event_type,
            target_branch=target_branch if event_type != "no_event" else None,
            start_min=start_min if event_type != "no_event" else None,
            duration_min=config.DEFAULT_DURATION_MIN,
            seed=seed,
            noise_std_db=noise_std_db,
        )
        det: DetectionOutput = run_detection_pipeline(
            graph=graph,
            telemetry=sim.telemetry,
            noise_std_db=noise_std_db,
            seed=seed,
        )
    st.session_state["scenario"] = sim
    st.session_state["detection"] = det
    st.session_state["focus_branch"] = (
        det.predicted_branch or target_branch or "SPL2_18"
    )
    if jump_to_detected and det.detected and det.first_alert_min is not None:
        offset = 1 if event_type == "fiber_cut" else 4
        st.session_state["replay_minute"] = min(
            config.DEFAULT_DURATION_MIN - 1, det.first_alert_min + offset
        )
    elif jump_to_minute is not None:
        st.session_state["replay_minute"] = min(
            config.DEFAULT_DURATION_MIN - 1, max(0, jump_to_minute)
        )
    else:
        st.session_state["replay_minute"] = 15
    st.session_state["playing"] = False


# ---------------------------------------------------------------------------
# Main App
# ---------------------------------------------------------------------------
def main() -> None:
    inject_custom_css()
    graph = get_cached_topology(config.DEFAULT_SEED)
    all_branches = list_branches(graph, level="SPL2")

    # Initialize default healthy baseline on first load
    if "scenario" not in st.session_state:
        run_and_store_scenario(
            event_type="no_event",
            target_branch="SPL2_18",
            start_min=40,
            noise_std_db=config.BASELINE_NOISE_STD_DB,
            seed=42,
            jump_to_minute=45,
        )

    eval_data, eval_error = load_eval_results()

    # Simulated Data Banner
    st.markdown(
        """
        <div class="sim-banner">
            <div>
                <span class="sim-pill">SIMULATED DATA</span>
                <strong>FiberPulse</strong> — Virtual Fiber Sensing over Standard PON Telemetry
                (Team <em>Ctrl+Alt+Inno</em> · Nokia Ideathon 2026)
            </div>
            <div class="mono" style="color:#94A3B8; font-size:0.80rem;">
                500 ONTs · 1 sample/min · Zero new hardware · Mock Domain Controller
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_live, tab_results = st.tabs(
        ["📡 Live PON Monitor & Fault Replay", "📊 Evaluation Results, Confidence, Cost & Limits"]
    )

    # ===================================================================
    # TAB 1: LIVE MONITOR
    # ===================================================================
    with tab_live:
        sim: ScenarioResult = st.session_state["scenario"]
        det: DetectionOutput = st.session_state["detection"]
        cur_min: int = int(st.session_state.get("replay_minute", 45))

        # Action & Scenario Bar (one-click Inject Fault!)
        ctrl_col1, ctrl_col2, ctrl_col3, ctrl_col4 = st.columns([1.45, 1.25, 1.1, 1.1])
        with ctrl_col1:
            selected_fault = st.selectbox(
                "Fault signature to inject",
                options=["fiber_cut", "water_ingress", "heat_drift", "construction_vibration"],
                format_func=lambda x: {
                    "fiber_cut": "Fiber Cut (Sudden LOS)",
                    "water_ingress": "Water Ingress (Gradual Attenuation)",
                    "heat_drift": "Heat Drift (Slow Thermal Curve)",
                    "construction_vibration": "Construction Vibration (Bursts)",
                }[x],
            )
        with ctrl_col2:
            default_branch_idx = all_branches.index("SPL2_18") if "SPL2_18" in all_branches else 0
            selected_branch = st.selectbox(
                "Target splitter branch",
                options=all_branches,
                index=default_branch_idx,
            )
        with ctrl_col3:
            selected_noise = st.slider(
                "Optical noise (dB σ)",
                min_value=0.15,
                max_value=0.90,
                value=0.25,
                step=0.05,
            )
        with ctrl_col4:
            st.markdown("<div style='height:1.65rem'></div>", unsafe_allow_html=True)
            b_inject, b_reset = st.columns(2)
            with b_inject:
                if st.button("⚡ Inject Fault", type="primary", width="stretch"):
                    inject_start = 40
                    run_and_store_scenario(
                        event_type=selected_fault,
                        target_branch=selected_branch,
                        start_min=inject_start,
                        noise_std_db=selected_noise,
                        seed=int(time.time()) % 10000,
                        jump_to_minute=inject_start + 10,
                        jump_to_detected=True,
                    )
                    st.rerun()
            with b_reset:
                if st.button("↺ Healthy", width="stretch"):
                    run_and_store_scenario(
                        event_type="no_event",
                        target_branch=selected_branch,
                        start_min=40,
                        noise_std_db=selected_noise,
                        seed=42,
                        jump_to_minute=45,
                    )
                    st.rerun()

        # Re-read state in case unchanged
        sim = st.session_state["scenario"]
        det = st.session_state["detection"]
        cur_min = int(st.session_state.get("replay_minute", 45))

        tm_now = det.telemetry_annotated[det.telemetry_annotated["minute"] == cur_min]
        onts_crit = int((tm_now["health_status"] == "Critical").sum())
        onts_deg = int((tm_now["health_status"] == "Degraded").sum())
        onts_online = len(tm_now) - onts_crit
        total_onts = len(tm_now)
        active_alert = det.minute_alerts.get(cur_min)

        # Carry forward ongoing alert across brief vibration gaps once detected
        if active_alert is None and det.detected and det.first_alert_min is not None and cur_min >= det.first_alert_min:
            earlier_mins = [m for m in det.minute_alerts if m <= cur_min]
            if earlier_mins and sim.event_type != "no_event":
                active_alert = det.minute_alerts[max(earlier_mins)]

        active_alerts_count = 1 if active_alert is not None else 0
        eval_det_rate = (
            f"{eval_data['summary_metrics']['detection_rate_pct']}%"
            if eval_data
            else "N/A"
        )
        eval_avg_delay = (
            f"{eval_data['summary_metrics']['avg_detection_delay_min']} min"
            if eval_data
            else "N/A"
        )

        # Top KPI Strip
        k1, k2, k3, k4 = st.columns(4)
        with k1:
            if onts_crit > 0:
                online_color = STATUS_RED
                online_sub = f"■ {onts_crit} ONTs Critical / LOS"
            elif onts_deg > 0:
                online_color = STATUS_AMBER
                online_sub = f"▲ {onts_deg} ONTs Degraded (online)"
            else:
                online_color = STATUS_GREEN
                online_sub = "● All ONTs above sensitivity"
            st.markdown(
                f"""
                <div class="kpi-card">
                    <div class="kpi-label">ONTs Online (Min {cur_min})</div>
                    <div class="kpi-value" style="color:{online_color};">{onts_online} / {total_onts}</div>
                    <div class="kpi-sub">{online_sub}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with k2:
            alert_color = STATUS_RED if active_alerts_count > 0 else STATUS_GREEN
            alert_label = "▲ Branch Fault Active" if active_alerts_count > 0 else "✓ Network Nominal"
            st.markdown(
                f"""
                <div class="kpi-card">
                    <div class="kpi-label">Active Alerts</div>
                    <div class="kpi-value" style="color:{alert_color};">{active_alerts_count}</div>
                    <div class="kpi-sub">{alert_label}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with k3:
            st.markdown(
                f"""
                <div class="kpi-card">
                    <div class="kpi-label">Eval Detection Rate</div>
                    <div class="kpi-value" style="color:{ACCENT_CYAN};">{eval_det_rate}</div>
                    <div class="kpi-sub">Computed from {eval_data['num_scenarios'] if eval_data else 0} simulated runs</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with k4:
            st.markdown(
                f"""
                <div class="kpi-card">
                    <div class="kpi-label">Avg Detection Delay</div>
                    <div class="kpi-value" style="color:{TEXT_PRIMARY};">{eval_avg_delay}</div>
                    <div class="kpi-sub">1-min polling interval (simulated)</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)

        # Central Network Map + Right Alert & Mock Ticket Panel
        map_col, alert_col = st.columns([1.65, 1.0])

        with map_col:
            faulty_branch_map = active_alert.branch_id if active_alert is not None else None
            fault_lbl_map = (
                active_alert.predicted_event_type.replace("_", " ").upper()
                if active_alert is not None
                else None
            )
            st.markdown(
                '<div style="font-weight:600; font-size:0.98rem; margin-bottom:0.4rem;">'
                '🗺️ PON Optical Topology Map (Simulated Neighborhood Grid)</div>',
                unsafe_allow_html=True,
            )
            map_fig = build_network_map_figure(
                graph=graph,
                telemetry_minute=tm_now,
                faulty_branch=faulty_branch_map,
                fault_label=fault_lbl_map,
            )
            st.plotly_chart(map_fig, width="stretch", config={"displayModeBar": False})

        with alert_col:
            if active_alert is None:
                if sim.event_type != "no_event" and not det.detected and sim.target_branch == "SPL2_0":
                    st.warning(
                        "Branch **SPL2_0** only has **1 ONT** — FiberPulse intentionally treats single-ONT branches as structural blind spots (0% confidence) to avoid false branch dispatches when one home router powers off."
                    )
                st.markdown(
                    """
                    <div class="fp-card">
                        <span class="badge badge-green">✓ NOMINAL — NO ACTIVE FAULT</span>
                        <h4 style="margin:0.2rem 0 0.5rem 0;">Domain Controller Standby</h4>
                        <p style="color:#94A3B8; font-size:0.90rem; margin-bottom:0.75rem;">
                            All 64 distribution branches are within normal optical power budget and FEC thresholds at the current replay minute.
                        </p>
                        <p style="color:#CBD5E1; font-size:0.86rem; margin:0;">
                            Click <strong>⚡ Inject Fault</strong> above (or scrub the replay slider past fault onset) to watch live detection, branch localization, and ticket generation.
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                is_crit = active_alert.predicted_event_type == "fiber_cut"
                badge_cls = "badge-red" if is_crit else "badge-amber"
                badge_txt = "■ CRITICAL FAULT" if is_crit else "▲ WARNING DEGRADATION"
                card_cls = "fp-alert-card" if is_crit else "fp-alert-card is-warning"
                blind_note = (
                    "⚠ Low ONT count — blind-spot risk"
                    if active_alert.blind_spot
                    else "✓ Multi-ONT branch consensus"
                )
                delay_text = (
                    f"{det.first_alert_min - sim.start_min} min"
                    if (det.first_alert_min is not None and sim.start_min is not None)
                    else "N/A"
                )
                st.markdown(
                    f"""
                    <div class="{card_cls}">
                        <span class="badge {badge_cls}">{badge_txt}</span>
                        <div style="font-size:1.08rem; font-weight:700; margin-bottom:0.45rem;">
                            {active_alert.predicted_event_type.replace('_', ' ').title()} Detected
                        </div>
                        <div style="font-size:0.88rem; color:#CBD5E1; line-height:1.6;">
                            <strong>Event Type:</strong> <span class="mono">{active_alert.predicted_event_type}</span><br/>
                            <strong>Localized Branch:</strong> <span class="mono">{active_alert.fault_point_label}</span><br/>
                            <strong>Affected ONTs:</strong> <span class="mono">{active_alert.affected_ont_count} / {active_alert.branch_total_onts}</span>
                            ({active_alert.affected_fraction * 100:.0f}%)<br/>
                            <strong>Detection Delay:</strong> <span class="mono">{delay_text}</span>
                            <span style="color:#94A3B8;">(onset min {sim.start_min} → alert min {det.first_alert_min})</span><br/>
                            <strong>Sensing Confidence:</strong> <span class="mono" style="color:#22D3EE;">{active_alert.confidence_pct}%</span>
                            <span style="color:#94A3B8;">({blind_note})</span>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.markdown(
                    "**Mock Ticket JSON (`MOCK — not sent to a real controller`)**"
                )
                if det.mock_ticket is not None:
                    live_ticket = dict(det.mock_ticket)
                    live_ticket["predicted_event_type"] = active_alert.predicted_event_type
                    live_ticket["detection_delay_min"] = (
                        det.first_alert_min - sim.start_min
                        if (det.first_alert_min is not None and sim.start_min is not None)
                        else None
                    )
                    live_ticket["replay_minute"] = cur_min
                    st.json(live_ticket)

        # Compact one-line status strip (replaces empty space above replay controls)
        focus_branch = st.session_state.get("focus_branch") or "SPL2_18"
        scenario_lbl = sim.event_type.replace("_", " ").title()
        state_lbl = (
            f"■ ALERT ({active_alert.branch_id})"
            if active_alert is not None
            else "✓ Nominal"
        )
        st.markdown(
            f"""
            <div class="status-strip">
                <div><strong>Scenario:</strong> <span class="mono" style="color:{TEXT_PRIMARY};">{scenario_lbl}</span></div>
                <div><strong>Focus Branch:</strong> <span class="mono" style="color:{ACCENT_CYAN};">{focus_branch}</span></div>
                <div><strong>Replay Minute:</strong> <span class="mono" style="color:{TEXT_PRIMARY};">{cur_min} / {config.DEFAULT_DURATION_MIN - 1}</span></div>
                <div><strong>Status:</strong> <span class="mono" style="color:{STATUS_RED if active_alert else STATUS_GREEN};">{state_lbl}</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Bottom Time-Series Chart + Replay Slider
        r_col1, r_col2, r_col3 = st.columns([0.55, 0.55, 4.0])
        with r_col1:
            if st.button("▶ Play" if not st.session_state.get("playing") else "⏸ Pause", width="stretch"):
                st.session_state["playing"] = not st.session_state.get("playing", False)
                st.rerun()
        with r_col2:
            if st.button("⏭ +5m", width="stretch"):
                st.session_state["playing"] = False
                st.session_state["replay_minute"] = min(config.DEFAULT_DURATION_MIN - 1, cur_min + 5)
                st.rerun()
        with r_col3:
            new_min = st.slider(
                "Time-series replay (minute)",
                min_value=0,
                max_value=config.DEFAULT_DURATION_MIN - 1,
                value=cur_min,
                key="replay_slider",
            )
            if new_min != cur_min:
                st.session_state["replay_minute"] = new_min
                st.session_state["playing"] = False

        ts_fig = build_timeseries_figure(
            telemetry=det.telemetry_annotated,
            focus_branch=focus_branch,
            current_minute=int(st.session_state["replay_minute"]),
            alert_minute=det.first_alert_min,
            fault_onset_minute=sim.start_min if sim.event_type != "no_event" else None,
        )
        st.plotly_chart(ts_fig, width="stretch", config={"displayModeBar": False})

        # Step replay forward smoothly if playing
        if st.session_state.get("playing", False):
            if st.session_state["replay_minute"] < config.DEFAULT_DURATION_MIN - 1:
                time.sleep(0.25)
                st.session_state["replay_minute"] += 1
                st.rerun()
            else:
                st.session_state["playing"] = False

    # ===================================================================
    # TAB 2: EVALUATION RESULTS, CONFIDENCE, COST & LIMITS
    # ===================================================================
    with tab_results:
        st.markdown("### 📊 Phase 3 Evaluation Results (Real Simulator Runs)")
        if eval_error is not None:
            st.error(eval_error)
        elif eval_data is not None:
            sm = eval_data["summary_metrics"]
            cond = eval_data.get("conditions", {})
            st.caption(
                f"Computed from {eval_data['num_scenarios']} simulated scenarios "
                f"({eval_data['num_fault_scenarios']} fault runs, {eval_data['num_no_event_scenarios']} no-event runs) "
                f"under variable noise (`{cond.get('noise_std_db_range', [0.28, 1.1])}` dB), "
                f"severity (`{cond.get('severity_range', [0.35, 1.25])}`x), overlapping events, "
                f"and unusual ONT baselines. Generated `{eval_data['generated_utc']}`."
            )

            c1, c2, c3, c4, c5, c6 = st.columns(6)
            c1.metric("Detection Rate", f"{sm['detection_rate_pct']}%")
            c2.metric("False-Alarm Rate", f"{sm['false_alarm_rate_pct']}%")
            c3.metric("Branch Localization", f"{sm['correct_branch_localization_rate_pct']}%")
            c4.metric("Classification Acc", f"{sm['event_classification_accuracy_pct']}%")
            c5.metric("Avg Delay", f"{sm['avg_detection_delay_min']} min")
            c6.metric("Median Delay", f"{sm['median_detection_delay_min']} min")

            tbl_col, cm_col = st.columns([1.3, 1.0])
            with tbl_col:
                st.markdown("**Per-Event Detection & Delay Breakdown**")
                per_ev_df = pd.DataFrame(eval_data["per_event_breakdown"]).rename(
                    columns={
                        "event_type": "Event Type",
                        "count": "Runs",
                        "detection_or_false_alarm_rate_pct": "Detection / FA (%)",
                        "localization_rate_pct": "Localization (%)",
                        "classification_accuracy_pct": "Classification Acc (%)",
                        "avg_delay_min": "Avg Delay (min)",
                    }
                )
                st.dataframe(per_ev_df, width="stretch", hide_index=True)

            with cm_col:
                st.markdown("**Confusion Matrix (True vs Predicted)**")
                cm = eval_data.get("confusion_matrix")
                if cm:
                    short_lbls = [
                        {"no_event": "no_ev", "fiber_cut": "cut", "water_ingress": "water", "heat_drift": "heat", "construction_vibration": "vib"}.get(x, x)
                        for x in cm["labels"]
                    ]
                    cm_mat = np.array(cm["matrix"], dtype=int)
                    cm_fig = go.Figure(
                        go.Heatmap(
                            z=cm_mat,
                            x=short_lbls,
                            y=short_lbls,
                            text=cm_mat.astype(str),
                            texttemplate="%{text}",
                            textfont=dict(size=13, family="JetBrains Mono"),
                            colorscale="Tealgrn",
                            showscale=False,
                        )
                    )
                    cm_fig.update_layout(
                        paper_bgcolor=BG_CARD,
                        plot_bgcolor=BG_MAIN,
                        height=255,
                        margin=dict(l=10, r=10, t=12, b=10),
                        xaxis=dict(title="Predicted", side="bottom"),
                        yaxis=dict(title="True", autorange="reversed"),
                        font=dict(color=TEXT_PRIMARY),
                    )
                    st.plotly_chart(cm_fig, width="stretch", config={"displayModeBar": False})

            st.info(
                f"**How detection delay is calculated:** {eval_data.get('delay_explanation', '')}"
            )

        st.divider()

        # Sensing Confidence Score & Blind Spots
        st.markdown("### 🎯 Branch Sensing Confidence Score & Blind Spots")
        st.markdown(
            "Formula: `Confidence(b) = 100 * (1 - exp(-N_b / 3)) * (SNR_b / (SNR_b + 3))` "
            "where `SNR_b = (3.0 * sqrt(N_b)) / sigma_noise` for `N_b >= 2`, and **`0%` (Blind Spot)** when `N_b < 2`."
        )
        conf_df = det.branch_confidence.sort_values(["confidence_pct", "branch_id"]).copy()
        conf_df["blind_spot_flag"] = conf_df["blind_spot"].map(
            lambda b: "BLIND SPOT" if b else "OK"
        )
        conf_col1, conf_col2 = st.columns([1.25, 1.0])
        with conf_col1:
            conf_fig = go.Figure(
                go.Bar(
                    x=conf_df["branch_id"],
                    y=conf_df["confidence_pct"],
                    marker_color=[
                        STATUS_RED if b else (STATUS_AMBER if c < 75 else STATUS_GREEN)
                        for b, c in zip(conf_df["blind_spot"], conf_df["confidence_pct"])
                    ],
                    hovertext=[
                        f"{r.branch_id}: {r.confidence_pct}% ({r.ont_count} ONTs, {r.tier})"
                        for r in conf_df.itertuples()
                    ],
                    hoverinfo="text",
                )
            )
            conf_fig.update_layout(
                paper_bgcolor=BG_CARD,
                plot_bgcolor=BG_MAIN,
                height=310,
                margin=dict(l=12, r=12, t=24, b=12),
                yaxis=dict(title="Confidence (%)", range=[0, 100], gridcolor="rgba(148,163,184,0.08)"),
                xaxis=dict(title="All 64 Branches (weakest to strongest)", showticklabels=False),
                font=dict(color=TEXT_PRIMARY),
            )
            st.plotly_chart(conf_fig, width="stretch", config={"displayModeBar": False})
        with conf_col2:
            all_branches_tbl = conf_df[
                ["branch_id", "feeder_id", "ont_count", "confidence_pct", "tier", "blind_spot_flag"]
            ].rename(
                columns={
                    "branch_id": "Branch",
                    "feeder_id": "Feeder",
                    "ont_count": "ONTs",
                    "confidence_pct": "Confidence (%)",
                    "tier": "Tier",
                    "blind_spot_flag": "Status",
                }
            )
            st.markdown("**All 64 Branches (Sorted Weakest First — Blind Spots Highlighted)**")
            st.dataframe(all_branches_tbl, width="stretch", hide_index=True, height=310)

        st.divider()

        # Cost Panel (Clearly labeled Assumptions) + Honest Limits Panel
        cost_col, lim_col = st.columns([1.25, 1.0])

        with cost_col:
            st.markdown("### 💰 Cost Comparison (`ASSUMPTIONS — Illustrative Estimate`)")
            st.info(
                "All financial figures below are editable **engineering assumptions**, not vendor quotes."
            )
            in1, in2, in3 = st.columns(3)
            with in1:
                n_branches = st.number_input("Branches", min_value=8, max_value=1024, value=64, step=8)
                fp_server = st.number_input("FiberPulse Server ($)", min_value=500, max_value=50000, value=int(config.DEFAULT_COSTS.fiberpulse_server_usd), step=500)
            with in2:
                hw_unit = st.number_input("Interrogator Unit ($/branch)", min_value=1000, max_value=100000, value=int(config.DEFAULT_COSTS.interrogator_unit_usd), step=1000)
                fp_ops = st.number_input("FiberPulse Annual Ops ($)", min_value=0, max_value=20000, value=int(config.DEFAULT_COSTS.fiberpulse_annual_ops_usd), step=200)
            with in3:
                hw_install = st.number_input("Install ($/branch)", min_value=0, max_value=20000, value=int(config.DEFAULT_COSTS.install_per_branch_usd), step=250)
                hw_maint = st.slider("HW Annual Maint (%)", min_value=0, max_value=25, value=int(config.DEFAULT_COSTS.annual_maint_pct * 100)) / 100.0

            costs = compute_cost_comparison(
                num_branches=int(n_branches),
                interrogator_unit_usd=float(hw_unit),
                install_per_branch_usd=float(hw_install),
                annual_maint_pct=float(hw_maint),
                fiberpulse_server_usd=float(fp_server),
                fiberpulse_annual_ops_usd=float(fp_ops),
                years=3,
            )
            mc1, mc2, mc3 = st.columns(3)
            mc1.metric("Dedicated HW (3-Yr TCO)", f"${costs['hw_tco']:,.0f}")
            mc2.metric("FiberPulse (3-Yr TCO)", f"${costs['fp_tco']:,.0f}")
            mc3.metric("Estimated Savings", f"{costs['savings_pct']}%", delta=f"${costs['savings_usd']:,.0f}")

        with lim_col:
            st.markdown("### ⚠️ Honest Limits & Next Steps")
            st.markdown(
                """
                <div class="fp-card" style="line-height:1.6;">
                    <ul style="margin:0; padding-left:1.2rem; color:#CBD5E1;">
                        <li><strong>1-minute telemetry polling:</strong> Captures step cuts and slow degradations; sub-second acoustic or transient events cannot be sensed at 1-min intervals.</li>
                        <li><strong>Simulated data only:</strong> Optical budgets, Gaussian noise, and fault signatures are simulated; field validation with real OLT/ONT telemetry is the next step.</li>
                        <li><strong>Structural blind spots:</strong> Branches with &lt;2 active ONTs cannot distinguish a branch fiber fault from a single home power outage.</li>
                        <li><strong>Domain-controller scope:</strong> Runs centrally in lightweight CPU Python (no ONT firmware changes or dedicated interrogator hardware).</li>
                    </ul>
                </div>
                """,
                unsafe_allow_html=True,
            )


if __name__ == "__main__":
    main()
