"""Phase 4 verification tests for dashboard figures, 4-fault demo flow, and exports."""

from pathlib import Path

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
    assert "confusion_matrix" in data
    assert "delay_explanation" in data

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


def test_all_four_fault_demo_flows_and_figures():
    graph = build_pon_topology(seed=42)
    for ev in ["fiber_cut", "water_ingress", "heat_drift", "construction_vibration"]:
        sim = simulate_scenario(
            graph, event_type=ev, target_branch="SPL2_18", start_min=40, seed=42
        )
        det = run_detection_pipeline(graph, sim.telemetry, seed=42)
        assert det.detected is True, f"{ev} failed to trigger"
        assert det.predicted_branch == "SPL2_18"
        assert det.predicted_event_type == ev
        assert det.first_alert_min is not None and det.first_alert_min >= 40
        assert len(det.minute_alerts) >= 1

        check_min = min(119, det.first_alert_min + (1 if ev == "fiber_cut" else 4))
        tm = det.telemetry_annotated[det.telemetry_annotated["minute"] == check_min]
        map_fig = build_network_map_figure(
            graph, tm, faulty_branch=det.predicted_branch, fault_label=ev.upper()
        )
        assert len(map_fig.data) >= 4

        ts_fig = build_timeseries_figure(
            det.telemetry_annotated,
            focus_branch="SPL2_18",
            current_minute=check_min,
            alert_minute=det.first_alert_min,
            fault_onset_minute=sim.start_min,
        )
        assert len(ts_fig.data) >= 3


def test_slide_exports_exist():
    exports_dir = Path(__file__).resolve().parent.parent / "exports"
    for fname in ["results.csv", "results_table.png", "fault_demo.png", "confidence_map.png"]:
        p = exports_dir / fname
        assert p.exists(), f"Missing exported asset: {p}"
        assert p.stat().st_size > 0
