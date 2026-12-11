"""
Phase 2: Fault Detection, Graph Localization, Event Classification & Confidence.

Pipeline:
1. Per-ONT baseline & rolling-window feature extraction.
2. Isolation Forest trained on each ONT's healthy warmup window + physical gate.
3. Topology-aware branch localization using the NetworkX PON tree.
4. Transparent rule-based event classification (cut / water / heat / vibration).
5. Documented Sensing Confidence Score per branch exposing blind spots.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import math
from typing import Dict, List, Optional

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

import config
from simulator import get_branch_onts, list_branches


@dataclass
class BranchAlert:
    """Alert snapshot for a single minute or overall scenario."""
    minute: int
    branch_id: str
    feeder_id: str
    affected_ont_count: int
    branch_total_onts: int
    affected_fraction: float
    mean_rx_drop_db: float
    mean_fec_errors: float
    reboots_in_window: int
    predicted_event_type: str
    confidence_pct: float
    blind_spot: bool
    fault_point_label: str


@dataclass
class DetectionOutput:
    """Full Phase 2 output for one simulated scenario."""
    detected: bool
    first_alert_min: Optional[int]
    predicted_branch: Optional[str]
    predicted_event_type: str
    confidence_pct: float
    blind_spot: bool
    affected_ont_count: int
    branch_total_onts: int
    fault_point_label: str
    telemetry_annotated: pd.DataFrame
    branch_confidence: pd.DataFrame
    minute_alerts: Dict[int, BranchAlert] = field(default_factory=dict)
    mock_ticket: Optional[Dict[str, object]] = None


def compute_branch_confidence(
    graph: nx.DiGraph,
    noise_std_db: float = config.BASELINE_NOISE_STD_DB,
    ref_drop_db: float = config.CONFIDENCE_REF_DROP_DB,
) -> pd.DataFrame:
    """
    Compute the Sensing Confidence Score (0-100%) for every SPL2 branch.

    Formula:
        If N_b < MIN_ALERT_ONTS (default 2):
            confidence = 0.0  (True blind spot: cannot separate branch fault from 1 home router)
        Else:
            SNR_b      = (ref_drop_db * sqrt(N_b)) / noise_std_db
            redundancy = 1 - exp(-N_b / 3.0)
            snr_factor = SNR_b / (SNR_b + 3.0)
            confidence = 100 * redundancy * snr_factor
    """
    rows = []
    safe_noise = max(float(noise_std_db), 1e-6)
    for branch_id in list_branches(graph, level="SPL2"):
        feeder_id = graph.nodes[branch_id]["feeder_id"]
        ont_count = len(get_branch_onts(graph, branch_id))

        if ont_count < config.MIN_ALERT_ONTS:
            conf = 0.0
            blind_spot = True
            tier = "Blind Spot"
        else:
            snr_b = (ref_drop_db * math.sqrt(ont_count)) / safe_noise
            redundancy = 1.0 - math.exp(-ont_count / 3.0)
            snr_factor = snr_b / (snr_b + 3.0)
            conf = round(100.0 * redundancy * snr_factor, 1)
            blind_spot = conf < 50.0
            if conf >= 75.0:
                tier = "High"
            elif conf >= 50.0:
                tier = "Moderate"
            else:
                tier = "Low / Blind-Spot Risk"

        rows.append(
            {
                "branch_id": branch_id,
                "feeder_id": feeder_id,
                "ont_count": ont_count,
                "confidence_pct": conf,
                "blind_spot": blind_spot,
                "tier": tier,
            }
        )

    return pd.DataFrame(rows)


def extract_ont_features(telemetry: pd.DataFrame) -> pd.DataFrame:
    """Compute per-ONT baseline deviation and 5-minute rolling-window features."""
    df = telemetry.sort_values(["ont_id", "minute"]).copy()

    # Estimate each ONT's own healthy Rx & FEC baseline from initial warmup minutes
    warmup = df[df["minute"] < config.BASELINE_WARMUP_MIN]
    if warmup.empty:
        warmup = df[df["minute"] <= df["minute"].min() + 10]

    ont_rx_base = warmup.groupby("ont_id")["rx_power_dbm"].median()
    ont_fec_base = warmup.groupby("ont_id")["fec_errors"].mean()

    df["ont_base_rx"] = df["ont_id"].map(ont_rx_base)
    df["ont_base_fec"] = df["ont_id"].map(ont_fec_base)
    df["rx_drop_db"] = df["ont_base_rx"] - df["rx_power_dbm"]
    df["fec_excess"] = np.maximum(0.0, df["fec_errors"] - df["ont_base_fec"])

    w = config.ROLLING_WINDOW_MIN
    grp = df.groupby("ont_id", sort=False)
    df["roll_mean_drop"] = grp["rx_drop_db"].rolling(w, min_periods=1).mean().to_numpy()
    df["roll_std_rx"] = grp["rx_power_dbm"].rolling(w, min_periods=2).std().fillna(0.0).to_numpy()
    df["roll_fec_excess"] = grp["fec_excess"].rolling(w, min_periods=1).mean().to_numpy()
    df["roll_reboots"] = grp["reboot_flag"].rolling(w, min_periods=1).sum().to_numpy()
    return df


def detect_ont_anomalies(
    features_df: pd.DataFrame,
    seed: int = config.DEFAULT_SEED,
) -> pd.DataFrame:
    """
    Run Isolation Forest trained on healthy warmup telemetry + physical guard.
    """
    df = features_df.copy()
    feature_cols = [
        "rx_drop_db",
        "roll_mean_drop",
        "roll_std_rx",
        "roll_fec_excess",
        "roll_reboots",
    ]

    train_mask = df["minute"] < config.BASELINE_WARMUP_MIN
    if train_mask.sum() < 50:
        train_mask = df["minute"] <= df["minute"].min() + 10

    x_train = df.loc[train_mask, feature_cols].to_numpy()
    x_all = df[feature_cols].to_numpy()

    iso = IsolationForest(
        n_estimators=60,
        contamination=0.008,
        random_state=seed,
        n_jobs=1,
    )
    iso.fit(x_train)
    raw_pred = iso.predict(x_all)  # -1 = outlier, 1 = normal

    # Physical sanity gate prevents tiny Gaussian jitter from causing branch false alarms
    physical_gate = (
        (df["rx_drop_db"] >= 1.15)
        | (df["roll_mean_drop"] >= 0.90)
        | (df["roll_std_rx"] >= 0.95)
        | (df["roll_fec_excess"] >= 15.0)
        | (df["roll_reboots"] >= 1)
    )

    df["is_anomaly"] = (raw_pred == -1) & physical_gate
    df["health_status"] = np.where(
        (df["rx_drop_db"] >= 10.0) | (df["rx_power_dbm"] <= config.ONT_SENSITIVITY_DBM),
        "Critical",
        np.where(df["is_anomaly"], "Degraded", "Healthy"),
    )
    return df


def classify_branch_signature(
    branch_series: pd.DataFrame,
    alert_start_min: int,
    branch_ont_count: int,
    max_minute: Optional[int] = None,
) -> str:
    """
    Classify a localized branch fault into one of the 4 physical event types
    using interpretable time-series signature features.
    """
    if max_minute is not None:
        window = branch_series[
            (branch_series["minute"] >= max(0, alert_start_min - 2))
            & (branch_series["minute"] <= max_minute)
        ]
    else:
        window = branch_series[branch_series["minute"] >= max(0, alert_start_min - 2)]

    if window.empty:
        return "heat_drift"

    drops = window["mean_rx_drop_db"].to_numpy()
    fecs = window["mean_fec_errors"].to_numpy()
    reboots = window["total_reboots"].to_numpy()
    mins = window["minute"].to_numpy()

    # Focus on post-alert behavior for slope/intermittency
    post_mask = mins >= alert_start_min
    post_drops = drops[post_mask] if post_mask.any() else drops
    post_fecs = fecs[post_mask] if post_mask.any() else fecs

    peak_drop = float(np.max(post_drops))
    # Largest 2-minute jump near onset
    onset_mask = (mins >= alert_start_min - 2) & (mins <= alert_start_min + 4)
    onset_drops = drops[onset_mask] if onset_mask.any() else drops
    step_jump = float(np.max(onset_drops) - np.min(onset_drops)) if len(onset_drops) >= 2 else 0.0
    onset_reboots = int(np.sum(reboots[onset_mask])) if onset_mask.any() else 0

    # 1. Fiber cut: large sudden step drop to LOS, sustained >=12 dB loss, or multi-ONT reboot spike
    if peak_drop >= 14.0 and (
        step_jump >= 10.0
        or float(np.median(post_drops)) >= 12.0
        or onset_reboots >= max(2, int(0.35 * branch_ont_count))
    ):
        return "fiber_cut"

    # 2. Construction vibration: drops repeatedly spike and recover toward baseline
    if len(post_drops) >= 4:
        quiet_frac = float(np.mean(post_drops < 1.25))
        drop_diff_std = float(np.std(np.diff(post_drops)))
        if quiet_frac >= 0.22 and drop_diff_std >= 0.70:
            return "construction_vibration"
        # Early vibration burst check (short window right after onset)
        if drop_diff_std >= 1.15 and np.mean(post_fecs) >= 18.0 and peak_drop < 12.0:
            return "construction_vibration"

    # 3. Water ingress: monotonic rise to significant attenuation + rising FEC
    if len(post_drops) >= 5:
        x = np.arange(len(post_drops), dtype=float)
        slope = float(np.polyfit(x[: min(30, len(x))], post_drops[: min(30, len(x))], 1)[0])
    else:
        slope = 0.0

    if peak_drop >= 3.5 and (slope >= 0.04 or np.mean(post_fecs) >= 22.0):
        return "water_ingress"

    # 4. Heat drift: slow low-amplitude smooth drift with minimal FEC impact
    return "heat_drift"


def build_mock_ticket(alert: BranchAlert, scenario_seed: int = 42) -> Dict[str, object]:
    """Generate a mock domain-controller trouble ticket JSON payload."""
    action_map = {
        "fiber_cut": "Dispatch field crew with OTDR to inspect splice/drop near branch splitter.",
        "water_ingress": "Schedule enclosure inspection and splice tray re-sealing (moisture ingress).",
        "heat_drift": "Monitor thermal margin; inspect aerial/pedestal cabinet ventilation.",
        "construction_vibration": "Check active civil works near duct route for mechanical stress.",
    }
    severity = "CRITICAL" if alert.predicted_event_type == "fiber_cut" else "WARNING"
    return {
        "mode": "MOCK_SIMULATED_DISPATCH",
        "dispatch_notice": "MOCK — not sent to a real controller",
        "target_system": "PON Domain Controller (Mock)",
        "simulated": True,
        "ticket_id": f"FP-{scenario_seed:04d}-{alert.branch_id}-M{alert.minute:03d}",
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "severity": severity,
        "predicted_event_type": alert.predicted_event_type,
        "suspected_fault_node": alert.branch_id,
        "parent_feeder": alert.feeder_id,
        "fault_point_description": alert.fault_point_label,
        "detected_at_minute": alert.minute,
        "affected_onts": f"{alert.affected_ont_count}/{alert.branch_total_onts}",
        "mean_rx_drop_db": round(alert.mean_rx_drop_db, 2),
        "sensing_confidence_pct": alert.confidence_pct,
        "blind_spot_warning": alert.blind_spot,
        "recommended_action": action_map.get(
            alert.predicted_event_type, "Inspect optical branch telemetry."
        ),
    }


def run_detection_pipeline(
    graph: nx.DiGraph,
    telemetry: pd.DataFrame,
    noise_std_db: float = config.BASELINE_NOISE_STD_DB,
    seed: int = config.DEFAULT_SEED,
) -> DetectionOutput:
    """
    Execute the full Phase 2 pipeline on one scenario's telemetry DataFrame.
    """
    branch_conf_df = compute_branch_confidence(graph, noise_std_db=noise_std_db)
    conf_lookup = branch_conf_df.set_index("branch_id").to_dict(orient="index")

    feat_df = extract_ont_features(telemetry)
    ann_df = detect_ont_anomalies(feat_df, seed=seed)

    # Pre-aggregate branch-level metrics per minute for fast localization & classification
    branch_agg = (
        ann_df.groupby(["branch_id", "feeder_id", "minute"], as_index=False)
        .agg(
            branch_total_onts=("ont_id", "count"),
            affected_ont_count=("is_anomaly", "sum"),
            mean_rx_drop_db=("rx_drop_db", "mean"),
            mean_fec_errors=("fec_errors", "mean"),
            total_reboots=("reboot_flag", "sum"),
        )
        .sort_values(["branch_id", "minute"])
    )
    branch_agg["affected_fraction"] = (
        branch_agg["affected_ont_count"] / branch_agg["branch_total_onts"]
    )

    # Evaluate candidate alerts per minute after warmup
    post_warmup = branch_agg[branch_agg["minute"] >= config.BASELINE_WARMUP_MIN]
    candidates = post_warmup[
        (post_warmup["affected_ont_count"] >= config.MIN_ALERT_ONTS)
        & (post_warmup["affected_fraction"] >= config.BRANCH_ALERT_FRACTION)
    ].copy()

    if candidates.empty:
        return DetectionOutput(
            detected=False,
            first_alert_min=None,
            predicted_branch=None,
            predicted_event_type="no_event",
            confidence_pct=0.0,
            blind_spot=False,
            affected_ont_count=0,
            branch_total_onts=0,
            fault_point_label="No branch fault detected",
            telemetry_annotated=ann_df,
            branch_confidence=branch_conf_df,
            minute_alerts={},
            mock_ticket=None,
        )

    # Score each candidate row: prioritize branches where a high fraction AND real Rx drop occur
    candidates["loc_score"] = (
        candidates["affected_fraction"] * 0.70
        + np.minimum(1.0, candidates["mean_rx_drop_db"] / 5.0) * 0.30
    )

    # Identify primary localized branch (most frequently top-ranked across alert minutes)
    top_per_min = candidates.sort_values(
        ["minute", "loc_score", "affected_ont_count"], ascending=[True, False, False]
    ).drop_duplicates(subset=["minute"], keep="first")

    predicted_branch = str(top_per_min["branch_id"].mode().iloc[0])
    branch_alert_rows = candidates[candidates["branch_id"] == predicted_branch]
    first_alert_min = int(branch_alert_rows["minute"].min())

    # Check if feeder-level outage happened (multiple SPL2 branches under same SPL1)
    feeder_id = str(graph.nodes[predicted_branch]["feeder_id"])
    at_first_min = candidates[
        (candidates["minute"] == first_alert_min) & (candidates["feeder_id"] == feeder_id)
    ]
    if len(at_first_min) >= 4:
        fault_point_label = f"Feeder Splitter {feeder_id} (multi-branch outage via {predicted_branch})"
    else:
        fault_point_label = f"Distribution Splitter {predicted_branch} (Feeder {feeder_id})"

    # Full-window classification for the localized branch
    branch_series = branch_agg[branch_agg["branch_id"] == predicted_branch]
    branch_total_onts = int(branch_series["branch_total_onts"].iloc[0])
    predicted_event = classify_branch_signature(
        branch_series,
        alert_start_min=first_alert_min,
        branch_ont_count=branch_total_onts,
    )

    c_info = conf_lookup[predicted_branch]

    # Build per-minute alert timeline for Phase 4 interactive replay
    minute_alerts: Dict[int, BranchAlert] = {}
    for _, row in branch_alert_rows.iterrows():
        m = int(row["minute"])
        live_event = classify_branch_signature(
            branch_series,
            alert_start_min=first_alert_min,
            branch_ont_count=branch_total_onts,
            max_minute=m,
        )
        minute_alerts[m] = BranchAlert(
            minute=m,
            branch_id=predicted_branch,
            feeder_id=feeder_id,
            affected_ont_count=int(row["affected_ont_count"]),
            branch_total_onts=branch_total_onts,
            affected_fraction=float(row["affected_fraction"]),
            mean_rx_drop_db=float(row["mean_rx_drop_db"]),
            mean_fec_errors=float(row["mean_fec_errors"]),
            reboots_in_window=int(row["total_reboots"]),
            predicted_event_type=live_event,
            confidence_pct=float(c_info["confidence_pct"]),
            blind_spot=bool(c_info["blind_spot"]),
            fault_point_label=fault_point_label,
        )

    peak_row = branch_alert_rows.sort_values("mean_rx_drop_db", ascending=False).iloc[0]
    summary_alert = BranchAlert(
        minute=first_alert_min,
        branch_id=predicted_branch,
        feeder_id=feeder_id,
        affected_ont_count=int(peak_row["affected_ont_count"]),
        branch_total_onts=branch_total_onts,
        affected_fraction=float(peak_row["affected_fraction"]),
        mean_rx_drop_db=float(peak_row["mean_rx_drop_db"]),
        mean_fec_errors=float(peak_row["mean_fec_errors"]),
        reboots_in_window=int(branch_alert_rows["total_reboots"].sum()),
        predicted_event_type=predicted_event,
        confidence_pct=float(c_info["confidence_pct"]),
        blind_spot=bool(c_info["blind_spot"]),
        fault_point_label=fault_point_label,
    )
    mock_ticket = build_mock_ticket(summary_alert, scenario_seed=seed)

    return DetectionOutput(
        detected=True,
        first_alert_min=first_alert_min,
        predicted_branch=predicted_branch,
        predicted_event_type=predicted_event,
        confidence_pct=float(c_info["confidence_pct"]),
        blind_spot=bool(c_info["blind_spot"]),
        affected_ont_count=int(peak_row["affected_ont_count"]),
        branch_total_onts=branch_total_onts,
        fault_point_label=fault_point_label,
        telemetry_annotated=ann_df,
        branch_confidence=branch_conf_df,
        minute_alerts=minute_alerts,
        mock_ticket=mock_ticket,
    )
