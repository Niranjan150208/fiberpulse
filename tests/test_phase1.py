"""Phase 1 verification tests for PON topology and telemetry simulator."""

import networkx as nx
import numpy as np

import config
from simulator import (
    build_pon_topology,
    get_branch_onts,
    get_ont_table,
    list_branches,
    simulate_scenario,
)


def test_topology_structure_and_size():
    graph = build_pon_topology(seed=42, target_onts=500)
    assert nx.is_tree(graph), "PON topology must be a valid directed tree"

    ont_df = get_ont_table(graph)
    assert len(ont_df) == 500
    assert len(list_branches(graph, "SPL1")) == 8
    assert len(list_branches(graph, "SPL2")) == 64

    # Map coordinates should be finite and clustered around neighborhood center
    assert ont_df["lat"].between(12.5, 13.5).all()
    assert ont_df["lon"].between(77.0, 78.2).all()

    # Power budget should place normal Rx in realistic GPON operating range
    assert ont_df["baseline_rx_dbm"].between(-26.0, -15.0).all()


def test_deterministic_seed():
    g1 = build_pon_topology(seed=99)
    g2 = build_pon_topology(seed=99)
    s1 = simulate_scenario(g1, event_type="water_ingress", target_branch="SPL2_10", start_min=30, seed=99)
    s2 = simulate_scenario(g2, event_type="water_ingress", target_branch="SPL2_10", start_min=30, seed=99)
    assert s1.telemetry.equals(s2.telemetry)
    assert s1.simulated is True


def test_event_signatures():
    graph = build_pon_topology(seed=42)
    branch = "SPL2_12"
    branch_onts = set(get_branch_onts(graph, branch))

    # 1. No-event baseline
    no_ev = simulate_scenario(graph, event_type="no_event", duration_min=90, seed=7)
    healthy_rx = no_ev.telemetry["rx_power_dbm"].mean()
    assert -23.0 < healthy_rx < -17.0

    # 2. Fiber cut -> sudden drop to LOS floor on affected branch
    cut = simulate_scenario(graph, event_type="fiber_cut", target_branch=branch, start_min=30, duration_min=90, seed=7)
    df_cut = cut.telemetry
    pre_cut = df_cut[(df_cut["ont_id"].isin(branch_onts)) & (df_cut["minute"] < 30)]["rx_power_dbm"].mean()
    post_cut = df_cut[(df_cut["ont_id"].isin(branch_onts)) & (df_cut["minute"] >= 31)]["rx_power_dbm"].mean()
    assert pre_cut - post_cut > 15.0

    # 3. Water ingress -> gradual ramp (end drop larger than start drop)
    water = simulate_scenario(graph, event_type="water_ingress", target_branch=branch, start_min=30, duration_min=90, seed=7)
    df_w = water.telemetry[water.telemetry["ont_id"].isin(branch_onts)]
    early_w = df_w[df_w["minute"].between(31, 35)]["rx_power_dbm"].mean()
    late_w = df_w[df_w["minute"].between(80, 89)]["rx_power_dbm"].mean()
    assert early_w - late_w > 3.0

    # 4. Heat drift -> smaller magnitude than fiber cut, zero reboots on branch
    heat = simulate_scenario(graph, event_type="heat_drift", target_branch=branch, start_min=30, duration_min=90, seed=7)
    df_h = heat.telemetry[heat.telemetry["ont_id"].isin(branch_onts)]
    assert df_h["rx_power_dbm"].min() > config.ONT_LOS_FLOOR_DBM + 5.0

    # 5. Construction vibration -> intermittent elevated FEC spikes
    vib = simulate_scenario(graph, event_type="construction_vibration", target_branch=branch, start_min=30, duration_min=90, seed=7)
    df_v = vib.telemetry[vib.telemetry["ont_id"].isin(branch_onts)]
    assert df_v[df_v["minute"] >= 30]["fec_errors"].max() > 30
