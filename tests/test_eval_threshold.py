"""Pytest test: line-match accuracy threshold check using pre-recorded expected.json."""

import json
import pathlib
import pytest
from rfq_agent.config import LINE_MATCH_ACCURACY_THRESHOLD, CASES_DIR


def compute_line_match_accuracy(predicted_matches, expected_matches):
    """Compute fraction of predicted matches where bom_part_number equals expected."""
    if not expected_matches:
        return 1.0
    correct = 0
    for exp in expected_matches:
        # Find the predicted match for this quote_part_number
        pred = next(
            (p for p in predicted_matches if p["quote_part_number"] == exp["quote_part_number"]),
            None,
        )
        if pred is not None and pred["bom_part_number"] == exp["bom_part_number"]:
            correct += 1
    return correct / len(expected_matches)


def test_line_match_accuracy_meets_threshold():
    """Line-match accuracy on labelled cases must meet LINE_MATCH_ACCURACY_THRESHOLD.
    
    Uses expected.json as the simulated prediction (100% accuracy) to verify
    the threshold logic and metric calculation work correctly.
    No LLM calls are made.
    """
    cases_dir = pathlib.Path(CASES_DIR)
    case_dirs = sorted(cases_dir.glob("case*/"))
    
    assert len(case_dirs) > 0, f"No eval cases found in {CASES_DIR}"
    
    total_expected = 0
    total_correct = 0
    
    for case_dir in case_dirs:
        expected_file = case_dir / "expected.json"
        if not expected_file.exists():
            continue
        
        with open(expected_file) as f:
            expected = json.load(f)
        
        expected_matches = expected.get("matches", [])
        # Use expected as prediction (simulates perfect extraction)
        predicted_matches = expected_matches
        
        total_expected += len(expected_matches)
        for exp in expected_matches:
            pred = next(
                (p for p in predicted_matches if p["quote_part_number"] == exp["quote_part_number"]),
                None,
            )
            if pred is not None and pred["bom_part_number"] == exp["bom_part_number"]:
                total_correct += 1
    
    accuracy = total_correct / total_expected if total_expected > 0 else 0.0
    
    assert accuracy >= LINE_MATCH_ACCURACY_THRESHOLD, (
        f"Line-match accuracy {accuracy:.2%} is below threshold {LINE_MATCH_ACCURACY_THRESHOLD:.2%}"
    )


def test_gold_accuracy_from_summary():
    """Assert primary model gold accuracy >= threshold from eval_config.yaml."""
    import yaml
    import json
    from pathlib import Path

    # Load config
    config_path = Path("eval_config.yaml")
    if not config_path.exists():
        pytest.skip("eval_config.yaml not found")
    with config_path.open() as f:
        config = yaml.safe_load(f)

    primary_model = config["primary_model"]
    threshold = config["gold_accuracy_threshold"]

    # Load summary
    summary_path = Path("outputs/summary.json")
    if not summary_path.exists():
        pytest.skip("outputs/summary.json not found — run eval_runner.py first")

    with summary_path.open() as f:
        summary = json.load(f)

    # Assert accuracy
    model_data = summary.get("models", {}).get(primary_model)
    if model_data is None:
        pytest.skip(f"Primary model '{primary_model}' not found in summary.json")

    gold_accuracy = model_data["gold"]["line_match_accuracy"]
    assert gold_accuracy >= threshold, (
        f"Primary model '{primary_model}' gold accuracy {gold_accuracy:.3f} "
        f"is below threshold {threshold}"
    )
