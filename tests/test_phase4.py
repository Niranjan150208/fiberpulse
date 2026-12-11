"""Phase 4 verification tests for dashboard figure builders and cost/eval helpers."""

from app import (
    build_network_map_figure,
    build_timeseries_figure,
    compute_cost_comparison,
    load_eval_results,
)
from detector import run_detection_pipeline
from simulator import build_pon_topology, simulate_scenario


def test_load_eval_results_and_missing_fallback(tmp_path):
    data, err = load_eval_results()
    assert err is None
    assert data is not None
    assert data["num_scenarios"] >= 100

    missing_data, missing_err = load_eval_results(tmp_path / "does_not_exist.json")
    assert missing_data is None
    assert missing_err is not None


def test_cost_comparison_math():
    c = compute_cost_comparison(
        num_branches=64,
        interrogator_unit_usd=12000,
        install_per_branch_usd=1500,
        annual_maint_pct=0.10,
        fiberpulse_server_usd=3000,
        fiberpulse_annual_ops_usd=1200,
        years=3,
    )
    assert c["hw_capex"] == 64 * 13500
    assert c["fp_tco"] == 3000 + 3 * 1200
    assert c["savings_usd"] > 0
    assert c["savings_pct"] > 90.0


def test_plotly_figures_render_cleanly():
    graph = build_pon_topology(seed=42)
    sim = simulate_scenario(
        graph, event_type="fiber_cut", target_branch="SPL2_18", start_min=40, seed=42
    )
    det = run_detection_pipeline(graph, sim.telemetry, seed=42)
    tm_42 = det.telemetry_annotated[det.telemetry_annotated["minute"] == 42]

    map_fig = build_network_map_figure(graph, tm_42, faulty_branch=det.predicted_branch)
    assert len(map_fig.data) >= 4

    ts_fig = build_timeseries_figure(
        det.telemetry_annotated,
        focus_branch="SPL2_18",
        current_minute=42,
        alert_minute=det.first_alert_min,
    )
    assert len(ts_fig.data) >= 3
