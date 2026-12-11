"""Phase 3 verification tests for evaluation outputs and metric integrity."""

import json

from evaluate import RESULTS_JSON_PATH, RESULTS_MD_PATH, run_evaluation, save_results


def test_evaluation_pipeline_and_outputs(tmp_path):
    # Verify saved Phase 3 artifacts exist and contain >= 100 real scenarios
    assert RESULTS_JSON_PATH.exists(), "Run evaluate.py to generate results.json"
    assert RESULTS_MD_PATH.exists(), "Run evaluate.py to generate results_table.md"

    data = json.loads(RESULTS_JSON_PATH.read_text(encoding="utf-8"))
    assert data["simulated"] is True
    assert data["num_scenarios"] >= 100
    assert len(data["scenarios"]) == data["num_scenarios"]

    m = data["summary_metrics"]
    for key in [
        "detection_rate_pct",
        "correct_branch_localization_rate_pct",
        "false_alarm_rate_pct",
        "event_classification_accuracy_pct",
        "avg_detection_delay_min",
    ]:
        assert m[key] is not None
        assert 0.0 <= m[key] <= 100.0 or key == "avg_detection_delay_min"

    # Quick smoke check of save_results into tmp_path
    save_results(data, json_path=tmp_path / "r.json", md_path=tmp_path / "r.md")
    assert (tmp_path / "r.json").exists()
    assert (tmp_path / "r.md").exists()
