"""
Slide-ready asset exporter for FiberPulse.

Reads real Phase 3 results (results.json) and executes real simulator +
detector runs to generate dark-theme (#0B0F14 / #22D3EE) PNGs and CSV
in d:\\PROJECTS\\new\\fiberpulse\\exports\\.

Usage:
    python export_assets.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd

import config
from detector import compute_branch_confidence, run_detection_pipeline
from evaluate import RESULTS_JSON_PATH, run_evaluation, save_results
from simulator import build_pon_topology, get_branch_onts, simulate_scenario


BASE_DIR = Path(__file__).resolve().parent
EXPORTS_DIR = BASE_DIR / "exports"

BG_MAIN = "#0B0F14"
BG_CARD = "#121923"
ACCENT_CYAN = "#22D3EE"
STATUS_GREEN = "#34D399"
STATUS_AMBER = "#FBBF24"
STATUS_RED = "#F87171"
TEXT_PRIMARY = "#F1F5F9"
TEXT_MUTED = "#94A3B8"
BORDER_HEX = "#243042"


def _load_or_run_results() -> dict:
    """Load real Phase 3 results from results.json (run evaluate if missing)."""
    if not RESULTS_JSON_PATH.exists():
        res = run_evaluation(num_scenarios=120, seed=config.DEFAULT_SEED, verbose=True)
        save_results(res)
        return res
    return json.loads(RESULTS_JSON_PATH.read_text(encoding="utf-8"))


def export_results_csv(results: dict, out_path: Path) -> None:
    """Save summary and per-event metrics from results.json to exports/results.csv."""
    sm = results["summary_metrics"]
    rows = [
        {
            "scope": "OVERALL_SUMMARY",
            "runs": results["num_scenarios"],
            "detection_or_false_alarm_pct": sm["detection_rate_pct"],
            "false_alarm_rate_pct": sm["false_alarm_rate_pct"],
            "localization_rate_pct": sm["correct_branch_localization_rate_pct"],
            "classification_accuracy_pct": sm["event_classification_accuracy_pct"],
            "avg_delay_min": sm["avg_detection_delay_min"],
            "median_delay_min": sm["median_detection_delay_min"],
        }
    ]
    for ev in results["per_event_breakdown"]:
        rows.append(
            {
                "scope": ev["event_type"],
                "runs": ev["count"],
                "detection_or_false_alarm_pct": ev["detection_or_false_alarm_rate_pct"],
                "false_alarm_rate_pct": (
                    ev["detection_or_false_alarm_rate_pct"]
                    if ev["event_type"] == "no_event"
                    else ""
                ),
                "localization_rate_pct": (
                    ev["localization_rate_pct"]
                    if ev["localization_rate_pct"] is not None
                    else ""
                ),
                "classification_accuracy_pct": ev["classification_accuracy_pct"],
                "avg_delay_min": (
                    ev["avg_delay_min"] if ev["avg_delay_min"] is not None else ""
                ),
                "median_delay_min": "",
            }
        )
    pd.DataFrame(rows).to_csv(out_path, index=False)


def export_results_table_png(results: dict, out_path: Path) -> None:
    """Render dark-theme slide table + confusion matrix from results.json."""
    sm = results["summary_metrics"]
    fig = plt.figure(figsize=(14, 8.2), dpi=200, facecolor=BG_MAIN)

    # Header
    fig.text(
        0.04,
        0.93,
        "FiberPulse — Evaluation Results (Simulated Data)",
        color=TEXT_PRIMARY,
        fontsize=22,
        fontweight="bold",
    )
    fig.text(
        0.04,
        0.89,
        f"{results['num_scenarios']} randomized PON scenarios  |  "
        f"Noise 0.28–1.10 dB  |  Severity 0.35–1.25x  |  "
        f"25% overlapping events  |  5% unusual ONT baselines",
        color=TEXT_MUTED,
        fontsize=11.5,
    )

    # 5 KPI Cards across top
    kpis = [
        ("Detection Rate", f"{sm['detection_rate_pct']}%", ACCENT_CYAN),
        ("Branch Localization", f"{sm['correct_branch_localization_rate_pct']}%", STATUS_GREEN),
        ("False-Alarm Rate", f"{sm['false_alarm_rate_pct']}%", STATUS_AMBER),
        ("Classification Acc", f"{sm['event_classification_accuracy_pct']}%", TEXT_PRIMARY),
        (
            "Detection Delay",
            f"{sm['avg_detection_delay_min']}m avg / {sm['median_detection_delay_min']}m med",
            ACCENT_CYAN,
        ),
    ]
    card_w = 0.172
    gap = 0.015
    for idx, (label, val, col) in enumerate(kpis):
        x0 = 0.04 + idx * (card_w + gap)
        ax_k = fig.add_axes([x0, 0.74, card_w, 0.115], facecolor=BG_CARD)
        ax_k.set_xticks([])
        ax_k.set_yticks([])
        for spine in ax_k.spines.values():
            spine.set_edgecolor(BORDER_HEX)
            spine.set_linewidth(1.4)
        ax_k.text(0.08, 0.68, label.upper(), color=TEXT_MUTED, fontsize=9.5, fontweight="bold")
        val_fs = 11.5 if idx == 4 else 21
        ax_k.text(0.08, 0.22, val, color=col, fontsize=val_fs, fontweight="bold")

    # Left: Per-event breakdown table
    ax_tbl = fig.add_axes([0.04, 0.14, 0.53, 0.54], facecolor=BG_CARD)
    ax_tbl.axis("off")
    ax_tbl.set_title(
        "Per-Event Breakdown (Computed from Simulator Runs)",
        color=TEXT_PRIMARY,
        fontsize=14,
        fontweight="bold",
        loc="left",
        pad=10,
    )

    col_labels = ["Event Type", "Runs", "Det / FA", "Localize", "Classify", "Avg Delay"]
    table_rows = []
    for ev in results["per_event_breakdown"]:
        name = ev["event_type"]
        det_str = (
            f"{ev['detection_or_false_alarm_rate_pct']}% FA"
            if name == "no_event"
            else f"{ev['detection_or_false_alarm_rate_pct']}%"
        )
        loc_str = "—" if ev["localization_rate_pct"] is None else f"{ev['localization_rate_pct']}%"
        dly_str = "—" if ev["avg_delay_min"] is None else f"{ev['avg_delay_min']} min"
        table_rows.append(
            [name, str(ev["count"]), det_str, loc_str, f"{ev['classification_accuracy_pct']}%", dly_str]
        )

    tbl = ax_tbl.table(
        cellText=table_rows,
        colLabels=col_labels,
        colWidths=[0.29, 0.09, 0.16, 0.15, 0.15, 0.16],
        cellLoc="center",
        loc="upper center",
        bbox=[0.0, 0.18, 1.0, 0.78],
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(10.2)
    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor(BORDER_HEX)
        cell.set_linewidth(1.0)
        if r == 0:
            cell.set_facecolor("#182230")
            cell.set_text_props(color=ACCENT_CYAN, fontweight="bold")
        else:
            cell.set_facecolor(BG_CARD if r % 2 == 1 else "#0F151E")
            cell.set_text_props(color=TEXT_PRIMARY, fontweight="bold" if c == 0 else "normal")

    # Right: Confusion matrix heatmap with dark-theme high-contrast colormap
    cm = results["confusion_matrix"]
    cm_mat = np.array(cm["matrix"], dtype=int)
    short_labels = ["no_ev", "cut", "water", "heat", "vib"]
    dark_cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
        "fp_dark", ["#0F1722", "#164E63", "#22D3EE"]
    )
    ax_cm = fig.add_axes([0.63, 0.19, 0.33, 0.48], facecolor=BG_CARD)
    ax_cm.imshow(cm_mat, cmap=dark_cmap, aspect="auto")
    ax_cm.set_xticks(range(len(short_labels)))
    ax_cm.set_yticks(range(len(short_labels)))
    ax_cm.set_xticklabels(short_labels, color=TEXT_PRIMARY, fontsize=10.5, fontweight="bold")
    ax_cm.set_yticklabels(short_labels, color=TEXT_PRIMARY, fontsize=10.5, fontweight="bold")
    ax_cm.set_xlabel("Predicted Event", color=TEXT_MUTED, fontsize=11, labelpad=8)
    ax_cm.set_ylabel("True Event", color=TEXT_MUTED, fontsize=11, labelpad=8)
    ax_cm.set_title(
        "5x5 Confusion Matrix", color=TEXT_PRIMARY, fontsize=14, fontweight="bold", pad=10
    )
    max_v = max(1, int(cm_mat.max()))
    for r in range(cm_mat.shape[0]):
        for c in range(cm_mat.shape[1]):
            val = int(cm_mat[r, c])
            txt_col = BG_MAIN if val > 0.55 * max_v else TEXT_PRIMARY
            ax_cm.text(
                c,
                r,
                str(val),
                ha="center",
                va="center",
                color=txt_col,
                fontsize=12.5,
                fontweight="bold",
            )

    fig.text(
        0.04,
        0.05,
        "Note: 1-minute telemetry polling requires a 5-min rolling window + branch consensus, so detection delay is > 1 min for gradual faults.",
        color=TEXT_MUTED,
        fontsize=10.5,
    )
    fig.savefig(out_path, facecolor=BG_MAIN, dpi=200)
    plt.close(fig)


def export_fault_demo_png(out_path: Path) -> None:
    """Run a real fiber_cut scenario and save map + Rx chart slide PNG."""
    graph = build_pon_topology(seed=config.DEFAULT_SEED, target_onts=config.TARGET_ONT_COUNT)
    target_branch = "SPL2_18"
    start_min = 40
    sim = simulate_scenario(
        graph=graph,
        event_type="fiber_cut",
        target_branch=target_branch,
        start_min=start_min,
        duration_min=120,
        seed=42,
        noise_std_db=0.25,
    )
    det = run_detection_pipeline(graph=graph, telemetry=sim.telemetry, noise_std_db=0.25, seed=42)

    alert_min = det.first_alert_min or (start_min + 1)
    delay_min = alert_min - start_min
    snap_min = min(119, alert_min + 2)
    tm_snap = det.telemetry_annotated[det.telemetry_annotated["minute"] == snap_min]
    faulty_onts = set(get_branch_onts(graph, target_branch))

    fig = plt.figure(figsize=(15, 8.2), dpi=200, facecolor=BG_MAIN)
    fig.text(
        0.035,
        0.935,
        "FiberPulse — Live Fiber Cut Detection & Branch Localization (Simulated Data)",
        color=TEXT_PRIMARY,
        fontsize=20,
        fontweight="bold",
    )
    fig.text(
        0.035,
        0.895,
        f"Event: {det.predicted_event_type.upper()}  |  "
        f"Localized: {det.fault_point_label}  |  "
        f"Affected ONTs: {det.affected_ont_count}/{det.branch_total_onts}  |  "
        f"Confidence: {det.confidence_pct}%  |  "
        f"Delay: {delay_min} min",
        color=ACCENT_CYAN,
        fontsize=12.5,
        fontweight="bold",
    )

    # Left: PON Topology Map
    ax_map = fig.add_axes([0.06, 0.10, 0.44, 0.74], facecolor=BG_CARD)
    for u, v in graph.edges():
        u_lon, u_lat = graph.nodes[u]["lon"], graph.nodes[u]["lat"]
        v_lon, v_lat = graph.nodes[v]["lon"], graph.nodes[v]["lat"]
        is_f = (u == target_branch) or (v == target_branch) or (v in faulty_onts)
        ax_map.plot(
            [u_lon, v_lon],
            [u_lat, v_lat],
            color=STATUS_RED if is_f else "#334155",
            linewidth=2.4 if is_f else 0.7,
            alpha=0.95 if is_f else 0.55,
            zorder=3 if is_f else 1,
        )

    ont_pos = {n: (d["lon"], d["lat"]) for n, d in graph.nodes(data=True) if d.get("node_type") == "ONT"}
    for status, col, marker, sz, lbl in [
        ("Healthy", STATUS_GREEN, "o", 22, "Healthy ONTs"),
        ("Degraded", STATUS_AMBER, "^", 40, "Degraded ONTs"),
        ("Critical", STATUS_RED, "s", 48, "Critical / LOS ONTs"),
    ]:
        sub = tm_snap[tm_snap["health_status"] == status]
        if sub.empty:
            continue
        xs = [ont_pos[o][0] for o in sub["ont_id"]]
        ys = [ont_pos[o][1] for o in sub["ont_id"]]
        ax_map.scatter(xs, ys, c=col, marker=marker, s=sz, label=f"{lbl} ({len(sub)})", zorder=4, edgecolors=BG_MAIN, linewidths=0.4)

    olt_lon, olt_lat = graph.nodes["OLT_0"]["lon"], graph.nodes["OLT_0"]["lat"]
    ax_map.scatter([olt_lon], [olt_lat], c=ACCENT_CYAN, marker="*", s=220, label="OLT_0", zorder=5)

    fb_lon, fb_lat = graph.nodes[target_branch]["lon"], graph.nodes[target_branch]["lat"]
    ring = patches.Circle((fb_lon, fb_lat), 0.008, fill=False, edgecolor=STATUS_RED, linewidth=2.5, zorder=6)
    ax_map.add_patch(ring)
    ax_map.text(
        fb_lon,
        fb_lat + 0.010,
        f"! FAULT: {target_branch}",
        color=STATUS_RED,
        fontsize=11,
        fontweight="bold",
        ha="center",
        zorder=7,
    )
    ax_map.set_title("Network Map (Branch Pulsed Red + Status Label)", color=TEXT_PRIMARY, fontsize=13, fontweight="bold", pad=10)
    ax_map.set_xlabel("Longitude (Synthetic Grid)", color=TEXT_MUTED, fontsize=10.5)
    ax_map.set_ylabel("Latitude", color=TEXT_MUTED, fontsize=10.5)
    ax_map.tick_params(colors=TEXT_MUTED, labelsize=9.5)
    for sp in ax_map.spines.values():
        sp.set_edgecolor(BORDER_HEX)
    ax_map.legend(loc="lower left", facecolor=BG_MAIN, edgecolor=BORDER_HEX, labelcolor=TEXT_PRIMARY, fontsize=9.5)

    # Right: Branch Rx Power + FEC time series
    b_df = (
        sim.telemetry[sim.telemetry["branch_id"] == target_branch]
        .groupby("minute", as_index=False)
        .agg(mean_rx=("rx_power_dbm", "mean"), mean_fec=("fec_errors", "mean"))
        .sort_values("minute")
    )
    net_df = (
        sim.telemetry[sim.telemetry["branch_id"] != target_branch]
        .groupby("minute", as_index=False)["rx_power_dbm"]
        .median()
    )

    ax_rx = fig.add_axes([0.56, 0.42, 0.40, 0.42], facecolor=BG_CARD)
    ax_rx.plot(net_df["minute"], net_df["rx_power_dbm"], color=STATUS_GREEN, linestyle=":", linewidth=1.8, label="Other Branches (Median)")
    ax_rx.plot(b_df["minute"], b_df["mean_rx"], color=ACCENT_CYAN, linewidth=2.6, label=f"{target_branch} Mean Rx")
    ax_rx.axvline(start_min, color=STATUS_AMBER, linestyle="--", linewidth=1.8, label=f"Fault Onset (min {start_min})")
    ax_rx.axvline(alert_min, color=STATUS_RED, linestyle="-.", linewidth=2.0, label=f"Detected (min {alert_min})")
    ax_rx.set_title(f"Optical Rx Power Drop — {target_branch}", color=TEXT_PRIMARY, fontsize=13, fontweight="bold", pad=10)
    ax_rx.set_ylabel("Rx Power (dBm)", color=TEXT_MUTED, fontsize=10.5)
    ax_rx.tick_params(colors=TEXT_MUTED, labelsize=9.5)
    ax_rx.grid(color="#1E293B", linestyle="-", linewidth=0.6)
    for sp in ax_rx.spines.values():
        sp.set_edgecolor(BORDER_HEX)
    ax_rx.legend(loc="lower left", facecolor=BG_MAIN, edgecolor=BORDER_HEX, labelcolor=TEXT_PRIMARY, fontsize=9.5)

    ax_fec = fig.add_axes([0.56, 0.10, 0.40, 0.24], facecolor=BG_CARD)
    ax_fec.bar(b_df["minute"], b_df["mean_fec"], color=STATUS_AMBER, alpha=0.85)
    ax_fec.axvline(start_min, color=STATUS_AMBER, linestyle="--", linewidth=1.6)
    ax_fec.axvline(alert_min, color=STATUS_RED, linestyle="-.", linewidth=1.8)
    ax_fec.set_title("Branch Mean FEC Errors / min", color=TEXT_PRIMARY, fontsize=12, fontweight="bold", pad=6)
    ax_fec.set_xlabel("Simulation Time (minutes)", color=TEXT_MUTED, fontsize=10.5)
    ax_fec.set_ylabel("FEC / min", color=TEXT_MUTED, fontsize=10.5)
    ax_fec.tick_params(colors=TEXT_MUTED, labelsize=9.5)
    ax_fec.grid(color="#1E293B", linestyle="-", linewidth=0.6)
    for sp in ax_fec.spines.values():
        sp.set_edgecolor(BORDER_HEX)

    fig.savefig(out_path, facecolor=BG_MAIN, dpi=200)
    plt.close(fig)


def export_confidence_map_png(out_path: Path) -> None:
    """Render dark-theme Sensing Confidence Map across all 64 branches."""
    graph = build_pon_topology(seed=config.DEFAULT_SEED, target_onts=config.TARGET_ONT_COUNT)
    conf_df = compute_branch_confidence(graph, noise_std_db=config.BASELINE_NOISE_STD_DB)
    conf_df["lon"] = conf_df["branch_id"].map(lambda b: graph.nodes[b]["lon"])
    conf_df["lat"] = conf_df["branch_id"].map(lambda b: graph.nodes[b]["lat"])

    fig = plt.figure(figsize=(14.5, 8.0), dpi=200, facecolor=BG_MAIN)
    fig.text(
        0.04,
        0.93,
        "FiberPulse — Branch Sensing Confidence Score & Blind Spots",
        color=TEXT_PRIMARY,
        fontsize=21,
        fontweight="bold",
    )
    fig.text(
        0.04,
        0.89,
        "Confidence(b) = 100 * (1 - exp(-N_b / 3)) * (SNR_b / (SNR_b + 3)) for N_b >= 2, and 0% for N_b < 2 (single-ONT blind spot)",
        color=ACCENT_CYAN,
        fontsize=11.5,
    )

    # Left: Spatial branch map colored by confidence score
    ax_m = fig.add_axes([0.06, 0.11, 0.44, 0.73], facecolor=BG_CARD)
    for u, v in graph.edges():
        if graph.nodes[v].get("node_type") in ("SPL1", "SPL2"):
            ax_m.plot(
                [graph.nodes[u]["lon"], graph.nodes[v]["lon"]],
                [graph.nodes[u]["lat"], graph.nodes[v]["lat"]],
                color="#334155",
                linewidth=1.0,
                zorder=1,
            )

    colors = [
        STATUS_RED if row.blind_spot else (STATUS_AMBER if row.confidence_pct < 75 else STATUS_GREEN)
        for row in conf_df.itertuples()
    ]
    sizes = [80 + row.ont_count * 16 for row in conf_df.itertuples()]
    ax_m.scatter(conf_df["lon"], conf_df["lat"], c=colors, s=sizes, zorder=3, edgecolors=BG_MAIN, linewidths=1.0)
    ax_m.scatter(
        [graph.nodes["OLT_0"]["lon"]],
        [graph.nodes["OLT_0"]["lat"]],
        c=ACCENT_CYAN,
        marker="*",
        s=240,
        zorder=4,
        label="OLT_0",
    )

    sparse_rows = list(conf_df[conf_df["ont_count"] < 6].itertuples())
    for i_sp, row in enumerate(sparse_rows):
        y_off = 0.011 if i_sp % 2 == 0 else -0.015
        ax_m.annotate(
            f"{row.branch_id} ({row.ont_count} ONT: {row.confidence_pct}%)",
            xy=(row.lon, row.lat),
            xytext=(row.lon - 0.028, row.lat + y_off),
            color=STATUS_RED if row.blind_spot else STATUS_AMBER,
            fontsize=9.5,
            fontweight="bold",
            ha="right",
            arrowprops=dict(arrowstyle="->", color=STATUS_RED if row.blind_spot else STATUS_AMBER, lw=1.2),
            zorder=5,
        )

    ax_m.set_title("Spatial Branch Confidence Map (64 Branches)", color=TEXT_PRIMARY, fontsize=13.5, fontweight="bold", pad=10)
    ax_m.set_xlabel("Longitude (Synthetic Grid)", color=TEXT_MUTED, fontsize=10.5)
    ax_m.set_ylabel("Latitude", color=TEXT_MUTED, fontsize=10.5)
    ax_m.tick_params(colors=TEXT_MUTED, labelsize=9.5)
    for sp in ax_m.spines.values():
        sp.set_edgecolor(BORDER_HEX)

    # Right: Weakest 12 branches bar chart
    weakest = conf_df.sort_values(["confidence_pct", "branch_id"]).head(12)
    ax_b = fig.add_axes([0.59, 0.11, 0.37, 0.73], facecolor=BG_CARD)
    bar_cols = [
        STATUS_RED if b else (STATUS_AMBER if c < 75 else STATUS_GREEN)
        for b, c in zip(weakest["blind_spot"], weakest["confidence_pct"])
    ]
    y_pos = np.arange(len(weakest))
    ax_b.barh(y_pos, weakest["confidence_pct"], color=bar_cols, height=0.68)
    ax_b.set_yticks(y_pos)
    ax_b.set_yticklabels(
        [f"{r.branch_id} ({r.ont_count} ONTs)" for r in weakest.itertuples()],
        color=TEXT_PRIMARY,
        fontsize=10.5,
        fontweight="bold",
    )
    ax_b.set_xlim(0, 108)
    ax_b.set_xlabel("Sensing Confidence Score (%)", color=TEXT_MUTED, fontsize=11)
    ax_b.set_title("Weakest Branches & Blind Spots", color=TEXT_PRIMARY, fontsize=13.5, fontweight="bold", pad=10)
    ax_b.tick_params(colors=TEXT_MUTED, labelsize=9.5)
    ax_b.grid(axis="x", color="#1E293B", linewidth=0.6)
    for sp in ax_b.spines.values():
        sp.set_edgecolor(BORDER_HEX)
    for i, r in enumerate(weakest.itertuples()):
        lbl = f"{r.confidence_pct}% ({r.tier})"
        ax_b.text(min(104, r.confidence_pct + 2), i, lbl, va="center", color=TEXT_PRIMARY, fontsize=9.5, fontweight="bold")

    fig.savefig(out_path, facecolor=BG_MAIN, dpi=200)
    plt.close(fig)


def main() -> None:
    EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
    results = _load_or_run_results()

    csv_path = EXPORTS_DIR / "results.csv"
    tbl_png = EXPORTS_DIR / "results_table.png"
    demo_png = EXPORTS_DIR / "fault_demo.png"
    conf_png = EXPORTS_DIR / "confidence_map.png"

    export_results_csv(results, csv_path)
    export_results_table_png(results, tbl_png)
    export_fault_demo_png(demo_png)
    export_confidence_map_png(conf_png)

    print("Exported slide assets to:", EXPORTS_DIR)
    for p in [csv_path, tbl_png, demo_png, conf_png]:
        print(f" - {p.name} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
