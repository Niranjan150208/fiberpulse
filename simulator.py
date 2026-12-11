"""
Phase 1: Simulated Passive Optical Network (PON) Telemetry Generator.

Builds a tree-structured PON using NetworkX:
    1 OLT -> 8 primary (1:8) splitters -> 64 secondary (1:8) splitters -> ~500 ONTs

Each ONT gets map coordinates and an optical power budget baseline derived
from config.py assumptions. One-minute telemetry (Rx power, FEC errors, reboot
flag) is simulated with Gaussian noise and four distinct fault signatures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Dict, List, Optional, Tuple

import networkx as nx
import numpy as np
import pandas as pd

import config


# Rough degree conversion near ~13 deg latitude for neighborhood map plotting
KM_TO_LAT_DEG = 1.0 / 110.57
KM_TO_LON_DEG = 1.0 / 108.0


@dataclass
class FaultSpec:
    """Definition of a single simulated fiber event."""
    event_type: str
    target_branch: str
    start_min: int
    severity: float = 1.0  # Multiplier around 1.0 to vary realistic intensity


@dataclass
class ScenarioResult:
    """Container for one complete simulated scenario and its ground truth."""
    telemetry: pd.DataFrame
    ont_table: pd.DataFrame
    event_type: str
    target_branch: Optional[str]
    affected_onts: List[str]
    start_min: Optional[int]
    duration_min: int
    seed: int
    noise_std_db: float
    secondary_fault: Optional[FaultSpec] = None
    simulated: bool = True
    extra: Dict[str, object] = field(default_factory=dict)


def get_splitter_loss_db(split_ratio: str) -> float:
    """Return passive optical loss (dB) for a configured splitter ratio."""
    if split_ratio == "1:8":
        return config.SPLITTER_LOSS_1_8_DB
    if split_ratio == "1:32":
        return config.SPLITTER_LOSS_1_32_DB
    raise ValueError(f"Unsupported splitter ratio: {split_ratio}")


def _allocate_onts_per_branch(
    num_branches: int,
    target_onts: int,
    max_per_branch: int = 8,
) -> List[int]:
    """
    Distribute target_onts across branches, leaving a few sparse branches.

    Sparse branches (2-5 ONTs) reflect real PONs with partially filled
    splitters and naturally create low-confidence blind spots for Phase 2.
    """
    if target_onts > num_branches * max_per_branch:
        raise ValueError("target_onts exceeds total splitter capacity.")

    counts = [max_per_branch] * num_branches
    deficit = (num_branches * max_per_branch) - target_onts

    # Carve out a few intentionally sparse branches first (if deficit allows):
    # e.g. 1-ONT true blind spot and 3-ONT low-confidence branch
    sparse_removals = [7, 5] if deficit >= 12 else [6, 4, 2]
    idx = 0
    for remove_amt in sparse_removals:
        if deficit >= remove_amt and idx < num_branches:
            counts[idx] -= remove_amt
            deficit -= remove_amt
            idx += 1

    # Spread any remaining deficit evenly
    while deficit > 0:
        if counts[idx % num_branches] > 1:
            counts[idx % num_branches] -= 1
            deficit -= 1
        idx += 1

    return counts


def build_pon_topology(
    seed: int = config.DEFAULT_SEED,
    target_onts: int = config.TARGET_ONT_COUNT,
) -> nx.DiGraph:
    """
    Build the PON tree graph with NetworkX and compute each ONT's Rx baseline.

    Node attributes include node_type ('OLT', 'SPL1', 'SPL2', 'ONT'),
    lat, lon, split_ratio (for splitters), and baseline_rx_dbm (for ONTs).
    Edge attributes include fiber_length_km.
    """
    rng = np.random.default_rng(seed)
    graph = nx.DiGraph()

    # 1. Root OLT node
    olt_id = "OLT_0"
    graph.add_node(
        olt_id,
        node_type="OLT",
        lat=config.MAP_CENTER_LAT,
        lon=config.MAP_CENTER_LON,
        feeder_id=None,
        branch_id=None,
    )

    num_feeders = config.NUM_FEEDER_SPLITTERS
    num_dist_per_feeder = config.NUM_DIST_PER_FEEDER
    total_branches = num_feeders * num_dist_per_feeder
    branch_ont_counts = _allocate_onts_per_branch(total_branches, target_onts)

    ont_counter = 0
    branch_counter = 0

    # 2. Primary 1:8 feeder splitters radiating out from the OLT
    for f_idx in range(num_feeders):
        feeder_id = f"SPL1_{f_idx}"
        angle = (2.0 * math.pi * f_idx / num_feeders) + rng.uniform(-0.15, 0.15)
        feeder_dist_km = float(rng.uniform(2.0, 5.0))

        f_lat = config.MAP_CENTER_LAT + feeder_dist_km * math.sin(angle) * KM_TO_LAT_DEG
        f_lon = config.MAP_CENTER_LON + feeder_dist_km * math.cos(angle) * KM_TO_LON_DEG

        graph.add_node(
            feeder_id,
            node_type="SPL1",
            split_ratio="1:8",
            lat=f_lat,
            lon=f_lon,
            feeder_id=feeder_id,
            branch_id=None,
        )
        graph.add_edge(olt_id, feeder_id, fiber_length_km=feeder_dist_km)

        # 3. Secondary 1:8 distribution splitters under each feeder splitter
        for d_idx in range(num_dist_per_feeder):
            branch_id = f"SPL2_{branch_counter}"
            sub_angle = angle + rng.uniform(-0.65, 0.65)
            dist_km = float(rng.uniform(0.5, 2.2))

            b_lat = f_lat + dist_km * math.sin(sub_angle) * KM_TO_LAT_DEG
            b_lon = f_lon + dist_km * math.cos(sub_angle) * KM_TO_LON_DEG

            graph.add_node(
                branch_id,
                node_type="SPL2",
                split_ratio="1:8",
                lat=b_lat,
                lon=b_lon,
                feeder_id=feeder_id,
                branch_id=branch_id,
            )
            graph.add_edge(feeder_id, branch_id, fiber_length_km=dist_km)

            # 4. ONTs (home fiber routers) under this distribution branch
            n_onts = branch_ont_counts[branch_counter]
            for _ in range(n_onts):
                ont_id = f"ONT_{ont_counter:03d}"
                drop_angle = rng.uniform(0.0, 2.0 * math.pi)
                drop_km = float(rng.uniform(0.05, 0.40))

                o_lat = b_lat + drop_km * math.sin(drop_angle) * KM_TO_LAT_DEG
                o_lon = b_lon + drop_km * math.cos(drop_angle) * KM_TO_LON_DEG

                total_fiber_km = feeder_dist_km + dist_km + drop_km
                splitter_loss = (
                    get_splitter_loss_db("1:8") + get_splitter_loss_db("1:8")
                )
                baseline_rx_dbm = (
                    config.OLT_TX_POWER_DBM
                    - (total_fiber_km * config.FIBER_LOSS_DB_PER_KM)
                    - splitter_loss
                    - config.CONNECTOR_SPLICE_LOSS_DB
                )

                graph.add_node(
                    ont_id,
                    node_type="ONT",
                    lat=o_lat,
                    lon=o_lon,
                    feeder_id=feeder_id,
                    branch_id=branch_id,
                    total_fiber_km=round(total_fiber_km, 3),
                    baseline_rx_dbm=round(baseline_rx_dbm, 3),
                )
                graph.add_edge(branch_id, ont_id, fiber_length_km=drop_km)
                ont_counter += 1

            branch_counter += 1

    return graph


def get_ont_table(graph: nx.DiGraph) -> pd.DataFrame:
    """Extract a clean DataFrame of all ONT metadata from the topology graph."""
    rows = []
    for node_id, attrs in graph.nodes(data=True):
        if attrs.get("node_type") == "ONT":
            rows.append(
                {
                    "ont_id": node_id,
                    "feeder_id": attrs["feeder_id"],
                    "branch_id": attrs["branch_id"],
                    "lat": attrs["lat"],
                    "lon": attrs["lon"],
                    "total_fiber_km": attrs["total_fiber_km"],
                    "baseline_rx_dbm": attrs["baseline_rx_dbm"],
                }
            )
    return pd.DataFrame(rows).sort_values("ont_id").reset_index(drop=True)


def get_branch_onts(graph: nx.DiGraph, branch_id: str) -> List[str]:
    """Return all ONT IDs downstream of a given splitter node (SPL1 or SPL2)."""
    if branch_id not in graph:
        raise ValueError(f"Unknown node id: {branch_id}")
    descendants = nx.descendants(graph, branch_id)
    return sorted(
        n for n in descendants if graph.nodes[n].get("node_type") == "ONT"
    )


def list_branches(graph: nx.DiGraph, level: str = "SPL2") -> List[str]:
    """Return sorted list of splitter IDs at the requested level ('SPL1' or 'SPL2')."""
    return sorted(
        n for n, d in graph.nodes(data=True) if d.get("node_type") == level
    )


def _apply_fault_arrays(
    rx_drop: np.ndarray,
    fec_extra: np.ndarray,
    reboots: np.ndarray,
    ont_indices: List[int],
    fault: FaultSpec,
    duration_min: int,
    rng: np.random.Generator,
) -> None:
    """
    Modify per-ONT (num_onts x duration_min) delta arrays in place for one fault.

    Each event type has a physically motivated signature over 1-min samples:
      - fiber_cut: sudden steep drop (>20 dB) to LOS floor + reboot on cut minute
      - water_ingress: gradual monotonic loss ramp + steadily climbing FEC errors
      - heat_drift: slow smooth thermal drift + mild FEC rise, no reboots
      - construction_vibration: intermittent bursty dips + sharp FEC bursts
    """
    t = np.arange(duration_min)
    active = t >= fault.start_min
    elapsed = np.maximum(0, t - fault.start_min)
    sev = fault.severity

    # Shared vibration schedule on the affected cable segment
    vib_burst_mask = np.zeros(duration_min, dtype=bool)
    if fault.event_type == "construction_vibration":
        cursor = fault.start_min
        while cursor < duration_min:
            burst_len = int(rng.integers(1, 4))
            vib_burst_mask[cursor : min(duration_min, cursor + burst_len)] = True
            gap = int(rng.integers(3, 9))
            cursor += burst_len + gap

    for idx in ont_indices:
        # Slight per-ONT variation (splice/bend tolerance)
        per_ont_scale = float(rng.uniform(0.88, 1.12))

        if fault.event_type == "fiber_cut":
            # Sudden permanent loss of signal (a physical fiber break always drops to near LOS)
            drop_mag = max(18.0, 26.0 * sev) * per_ont_scale
            rx_drop[idx, active] += drop_mag
            # Reboot flag trips when the ONT loses optical sync
            if fault.start_min < duration_min:
                reboots[idx, fault.start_min] = 1
                if fault.start_min + 1 < duration_min and rng.random() < 0.35:
                    reboots[idx, fault.start_min + 1] = 1
            # Brief FEC burst right at link transition
            if fault.start_min < duration_min:
                fec_extra[idx, fault.start_min] += rng.integers(80, 220)

        elif fault.event_type == "water_ingress":
            # Gradual monotonic attenuation growth (~0.14 dB/min)
            ramp_rate = 0.14 * sev * per_ont_scale
            max_drop = 8.5 * sev * per_ont_scale
            ramp = np.minimum(max_drop, elapsed * ramp_rate)
            rx_drop[idx, active] += ramp[active]
            # FEC rises smoothly as optical margin shrinks
            fec_extra[idx, active] += (ramp[active] ** 1.7) * 6.5

        elif fault.event_type == "heat_drift":
            # Slow smooth drift peaking gently over ~45-60 minutes
            period = 90.0
            drift_peak = 2.4 * sev * per_ont_scale
            drift = drift_peak * np.sin(np.pi * np.minimum(elapsed, period) / period)
            rx_drop[idx, active] += drift[active]
            fec_extra[idx, active] += drift[active] * 4.0

        elif fault.event_type == "construction_vibration":
            # Intermittent 1-3 minute bursts caused by heavy equipment nearby
            burst_amp = rng.uniform(2.5, 6.5, size=duration_min) * sev * per_ont_scale
            rx_drop[idx, vib_burst_mask] += burst_amp[vib_burst_mask]
            fec_extra[idx, vib_burst_mask] += burst_amp[vib_burst_mask] * rng.uniform(18, 35)
            # Occasional reboot on the strongest vibration hits
            severe_hits = vib_burst_mask & (burst_amp > 5.5)
            for m in np.where(severe_hits)[0]:
                if rng.random() < 0.25:
                    reboots[idx, m] = 1

        elif fault.event_type == "no_event":
            pass
        else:
            raise ValueError(f"Unknown event_type: {fault.event_type}")


def simulate_scenario(
    graph: nx.DiGraph,
    event_type: str = "no_event",
    target_branch: Optional[str] = None,
    start_min: Optional[int] = None,
    duration_min: int = config.DEFAULT_DURATION_MIN,
    seed: int = config.DEFAULT_SEED,
    noise_std_db: float = config.BASELINE_NOISE_STD_DB,
    severity: float = 1.0,
    secondary_fault: Optional[FaultSpec] = None,
    unusual_ont_frac: float = 0.0,
    stress_artifacts: bool = False,
) -> ScenarioResult:
    """
    Simulate 1-minute telemetry across all ONTs in the PON graph.

    Returns a ScenarioResult with tidy telemetry DataFrame and ground-truth info.
    """
    if event_type not in config.EVENT_TYPES:
        raise ValueError(f"event_type must be one of {config.EVENT_TYPES}")

    rng = np.random.default_rng(seed)
    ont_df = get_ont_table(graph)
    ont_ids = ont_df["ont_id"].tolist()
    ont_id_to_idx = {oid: i for i, oid in enumerate(ont_ids)}
    num_onts = len(ont_ids)

    # Choose branch and event start time if an event is active
    affected_onts: List[str] = []
    if event_type != "no_event":
        if target_branch is None:
            branches = list_branches(graph, level="SPL2")
            target_branch = str(rng.choice(branches))
        if start_min is None:
            # Leave at least 25 healthy minutes for baseline warmup
            start_min = int(rng.integers(25, max(26, duration_min - 35)))
        affected_onts = get_branch_onts(graph, target_branch)

    # Baseline arrays (num_onts x duration_min)
    baselines = ont_df["baseline_rx_dbm"].to_numpy()[:, None]
    rx_noise = rng.normal(0.0, noise_std_db, size=(num_onts, duration_min))
    rx_drop = np.zeros((num_onts, duration_min), dtype=float)
    fec_extra = np.zeros((num_onts, duration_min), dtype=float)
    reboots = np.zeros((num_onts, duration_min), dtype=int)

    # Tiny background chance of an isolated single-home reboot (e.g. user unplugs router)
    # Kept very small (0.0004/min/ONT) to test false-alarm resistance
    random_home_reboots = rng.random((num_onts, duration_min)) < 0.0004
    reboots[random_home_reboots] = 1

    # Optional realism stress: unusual per-ONT baselines (noisy/drifting home drops)
    if unusual_ont_frac > 0.0:
        n_unusual = max(1, int(round(num_onts * unusual_ont_frac)))
        unusual_idx = rng.choice(num_onts, size=n_unusual, replace=False)
        for u_idx in unusual_idx:
            # Extra baseline noise + gradual indoor patch-cord bend drift
            rx_noise[u_idx] += rng.normal(0.0, noise_std_db * 1.6, size=duration_min)
            drift_dir = float(rng.choice([-1.0, 1.0]))
            rx_drop[u_idx] += drift_dir * np.linspace(0.0, float(rng.uniform(0.6, 1.4)), duration_min)
            fec_extra[u_idx] += rng.integers(0, 6, size=duration_min)

    # Optional local power-strip / street-pole flicker on 2-4 homes of a random sparse branch
    if stress_artifacts and rng.random() < 0.14:
        flicker_branch = str(rng.choice(list_branches(graph, level="SPL2")))
        b_onts = get_branch_onts(graph, flicker_branch)
        k_homes = min(len(b_onts), int(rng.integers(2, 5)))
        if k_homes >= 2:
            chosen = rng.choice(b_onts, size=k_homes, replace=False)
            t_hit = int(rng.integers(25, max(26, duration_min - 10)))
            dur_hit = int(rng.integers(2, 5))
            for oid in chosen:
                o_i = ont_id_to_idx[str(oid)]
                rx_drop[o_i, t_hit : t_hit + dur_hit] += float(rng.uniform(1.4, 2.8))
                reboots[o_i, t_hit] = 1

    # Apply primary fault
    if event_type != "no_event" and target_branch is not None and start_min is not None:
        primary_indices = [ont_id_to_idx[oid] for oid in affected_onts]
        _apply_fault_arrays(
            rx_drop,
            fec_extra,
            reboots,
            primary_indices,
            FaultSpec(event_type=event_type, target_branch=target_branch, start_min=start_min, severity=severity),
            duration_min,
            rng,
        )

    # Optional overlapping secondary fault for realistic stress testing
    if secondary_fault is not None and secondary_fault.event_type != "no_event":
        sec_onts = get_branch_onts(graph, secondary_fault.target_branch)
        sec_indices = [ont_id_to_idx[oid] for oid in sec_onts]
        _apply_fault_arrays(
            rx_drop, fec_extra, reboots, sec_indices, secondary_fault, duration_min, rng
        )

    # Combine baseline + noise - attenuation drop, clipped at LOS receiver floor
    rx_power = np.clip(
        baselines + rx_noise - rx_drop,
        config.ONT_LOS_FLOOR_DBM,
        0.0,
    )

    # Background Poisson FEC errors + fault-induced FEC errors
    bg_fec = rng.poisson(config.BASELINE_FEC_MEAN, size=(num_onts, duration_min))
    fec_errors = np.maximum(0, bg_fec + np.round(fec_extra).astype(int))

    # Build tidy long DataFrame ordered by minute, ont_id
    minutes_grid = np.tile(np.arange(duration_min), num_onts)
    ont_col = np.repeat(ont_df["ont_id"].to_numpy(), duration_min)
    branch_col = np.repeat(ont_df["branch_id"].to_numpy(), duration_min)
    feeder_col = np.repeat(ont_df["feeder_id"].to_numpy(), duration_min)

    telemetry = pd.DataFrame(
        {
            "minute": minutes_grid,
            "ont_id": ont_col,
            "branch_id": branch_col,
            "feeder_id": feeder_col,
            "rx_power_dbm": np.round(rx_power.ravel(), 3),
            "fec_errors": fec_errors.ravel(),
            "reboot_flag": reboots.ravel(),
        }
    )

    return ScenarioResult(
        telemetry=telemetry,
        ont_table=ont_df,
        event_type=event_type,
        target_branch=target_branch,
        affected_onts=affected_onts,
        start_min=start_min,
        duration_min=duration_min,
        seed=seed,
        noise_std_db=noise_std_db,
        secondary_fault=secondary_fault,
        simulated=True,
    )
