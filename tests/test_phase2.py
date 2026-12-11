"""Phase 2 verification tests for detection, localization, classification, and confidence."""

from detector import compute_branch_confidence, run_detection_pipeline
from simulator import build_pon_topology, simulate_scenario


def test_confidence_score_and_blind_spots():
    graph = build_pon_topology(seed=42, target_onts=500)
    low_noise = compute_branch_confidence(graph, noise_std_db=0.25)
    high_noise = compute_branch_confidence(graph, noise_std_db=1.2)

    # SPL2_0 was allocated 1 ONT -> true blind spot
    spl0 = low_noise[low_noise["branch_id"] == "SPL2_0"].iloc[0]
    assert spl0["ont_count"] == 1
    assert spl0["confidence_pct"] == 0.0
    assert bool(spl0["blind_spot"]) is True

    # Full 8-ONT branch should have much higher confidence than sparse 3-ONT branch
    spl1 = low_noise[low_noise["branch_id"] == "SPL2_1"].iloc[0]
    spl10 = low_noise[low_noise["branch_id"] == "SPL2_10"].iloc[0]
    assert spl1["ont_count"] == 3
    assert spl10["ont_count"] == 8
    assert spl10["confidence_pct"] > spl1["confidence_pct"]

    # Higher noise reduces confidence on 8-ONT branches
    spl10_noisy = high_noise[high_noise["branch_id"] == "SPL2_10"].iloc[0]
    assert spl10_noisy["confidence_pct"] < spl10["confidence_pct"]


def test_no_event_no_false_alarm():
    graph = build_pon_topology(seed=42)
    sim = simulate_scenario(graph, event_type="no_event", duration_min=100, seed=42)
    out = run_detection_pipeline(graph, sim.telemetry, seed=42)
    assert out.detected is False
    assert out.predicted_event_type == "no_event"
    assert out.mock_ticket is None


def test_all_four_fault_types_detected_and_localized():
    graph = build_pon_topology(seed=42)
    branch = "SPL2_18"

    for ev in ["fiber_cut", "water_ingress", "heat_drift", "construction_vibration"]:
        sim = simulate_scenario(
            graph,
            event_type=ev,
            target_branch=branch,
            start_min=30,
            duration_min=120,
            seed=123,
        )
        out = run_detection_pipeline(graph, sim.telemetry, seed=123)
        assert out.detected is True, f"{ev} was not detected"
        assert out.predicted_branch == branch, f"{ev} localized to {out.predicted_branch}"
        assert out.predicted_event_type == ev, f"{ev} misclassified as {out.predicted_event_type}"
        assert out.first_alert_min is not None and out.first_alert_min >= 30
        assert out.mock_ticket is not None
        assert out.mock_ticket["simulated"] is True
        assert out.mock_ticket["mode"] == "MOCK_SIMULATED_DISPATCH"
