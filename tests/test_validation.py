"""Tests for input validation and assessment export utilities."""

from __future__ import annotations

import csv
import io
import json

import pytest

from src.config import EXPORT_DISCLAIMER
from src.predictor import export_results_csv, export_results_json
from src.preprocessing import SymptomValidationError, validate_selected_symptoms


@pytest.mark.parametrize("empty_input", [[], (), None])
def test_empty_symptom_validation(empty_input) -> None:
    """Empty or None symptom selections raise SymptomValidationError."""
    with pytest.raises(SymptomValidationError, match="at least one symptom"):
        validate_selected_symptoms(empty_input)


def test_raw_string_input_rejected() -> None:
    """Passing a plain string instead of a collection of symptoms is rejected."""
    with pytest.raises(SymptomValidationError, match="list or collection"):
        validate_selected_symptoms("fever")


@pytest.mark.parametrize(
    "invalid_input",
    [
        ["unknown_symptom"],
        ["Fever", "toothache"],
        ["   "],
        [123],
    ],
)
def test_unsupported_symptom_validation(invalid_input) -> None:
    """Unsupported or malformed symptom entries raise SymptomValidationError."""
    with pytest.raises(SymptomValidationError):
        validate_selected_symptoms(invalid_input)


def test_duplicate_symptoms_are_deduplicated() -> None:
    """Duplicate display/key forms collapse cleanly while preserving order."""
    result = validate_selected_symptoms(["Fever", "fever", "Cough", "Sore throat", "cough"])
    assert result == ["fever", "cough", "sore_throat"]


def test_export_results_json_and_csv_include_required_fields() -> None:
    """JSON and CSV exports contain timestamp, symptoms, scores, version, and disclaimer."""
    sample_result = {
        "status": "success",
        "has_predictions": True,
        "selected_symptoms": ["fever", "cough"],
        "selected_symptom_labels": ["Fever", "Cough"],
        "predictions": [
            {
                "condition": "Influenza",
                "confidence": 0.72,
                "confidence_percent": 72.0,
                "description": "Synthetic demo description.",
            }
        ],
        "model_version": "1.0.0",
    }

    json_text = export_results_json(sample_result, symptom_duration="1–3 days")
    parsed = json.loads(json_text)
    assert parsed["model_version"] == "1.0.0"
    assert parsed["selected_symptoms"] == ["Fever", "Cough"]
    assert parsed["predicted_conditions"][0]["condition"] == "Influenza"
    assert parsed["disclaimer"] == EXPORT_DISCLAIMER

    csv_text = export_results_csv(sample_result, symptom_duration="1–3 days")
    rows = list(csv.reader(io.StringIO(csv_text)))
    assert len(rows) == 2
    assert rows[0][5] == "predicted_condition"
    assert rows[1][5] == "Influenza"
    assert rows[1][8] == EXPORT_DISCLAIMER


def test_export_results_csv_no_prediction_state() -> None:
    """CSV export still emits a valid row when no prediction meets threshold."""
    no_pred_result = {
        "status": "no_prediction",
        "has_predictions": False,
        "selected_symptoms": ["fatigue"],
        "selected_symptom_labels": ["Fatigue"],
        "predictions": [],
        "model_version": "1.0.0",
    }
    csv_text = export_results_csv(no_pred_result)
    rows = list(csv.reader(io.StringIO(csv_text)))
    assert len(rows) == 2
    assert rows[1][5] == "No confident prediction"
