"""Tests for model loading, prediction pipeline, ranking, and error handling."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import joblib
import numpy as np
import pytest

from src.config import CONDITION_LABELS, SYMPTOM_FEATURES
from src.predictor import ModelLoadError, PredictionError, SymptomPredictor
from src.preprocessing import SymptomValidationError


def test_model_loading_succeeds(trained_artifacts: Tuple[Path, Path, Path]) -> None:
    """Trained model artifact loads cleanly with expected features and labels."""
    _, model_path, _ = trained_artifacts
    predictor = SymptomPredictor(model_path=model_path)
    artifact = predictor.load_model()

    assert predictor.is_loaded
    assert predictor.feature_names == SYMPTOM_FEATURES
    assert set(predictor.class_labels) == set(CONDITION_LABELS)
    assert "model" in artifact


def test_missing_model_file_raises_model_load_error(tmp_path: Path) -> None:
    """Missing model file raises a clear ModelLoadError."""
    missing_path = tmp_path / "does_not_exist.joblib"
    predictor = SymptomPredictor(model_path=missing_path)
    with pytest.raises(ModelLoadError, match="missing"):
        predictor.load_model()


def test_corrupted_model_file_raises_model_load_error(tmp_path: Path) -> None:
    """Corrupted or invalid model bundles raise ModelLoadError."""
    corrupt_path = tmp_path / "corrupt.joblib"
    corrupt_path.write_text("not a valid joblib payload", encoding="utf-8")

    predictor = SymptomPredictor(model_path=corrupt_path)
    with pytest.raises(ModelLoadError, match="corrupted"):
        predictor.load_model()

    bad_bundle_path = tmp_path / "bad_bundle.joblib"
    joblib.dump({"unexpected": 123}, bad_bundle_path)
    bad_predictor = SymptomPredictor(model_path=bad_bundle_path)
    with pytest.raises(ModelLoadError, match="missing required metadata"):
        bad_predictor.load_model()


def test_prediction_output_structure_and_ranking(predictor: SymptomPredictor) -> None:
    """Predictions return up to top 3 sorted matches with valid confidence scores."""
    result = predictor.predict(["Fever", "Cough", "Chills", "Muscle pain"])

    assert result["status"] == "success"
    assert result["has_predictions"] is True
    assert result["selected_symptoms"] == ["fever", "chills", "cough", "muscle_pain"] or set(
        result["selected_symptoms"]
    ) == {"fever", "cough", "chills", "muscle_pain"}

    predictions = result["predictions"]
    assert 1 <= len(predictions) <= 3

    confidences = [item["confidence"] for item in predictions]
    for item in predictions:
        assert set(item.keys()) == {
            "condition",
            "confidence",
            "confidence_percent",
            "description",
        }
        assert item["condition"] in CONDITION_LABELS
        assert 0.0 <= item["confidence"] <= 1.0
        assert 0.0 <= item["confidence_percent"] <= 100.0
        assert isinstance(item["description"], str) and len(item["description"]) > 10

    # Strictly descending (non-increasing) order
    assert confidences == sorted(confidences, reverse=True)


def test_no_prediction_handling_when_below_threshold(predictor: SymptomPredictor) -> None:
    """When no prediction meets the threshold, return clean no_prediction state."""
    result = predictor.predict(["Fatigue"], min_confidence_threshold=0.99)

    assert result["status"] == "no_prediction"
    assert result["has_predictions"] is False
    assert result["predictions"] == []
    assert result["message"] is not None
    assert "could not generate" in result["message"].lower()


def test_predict_propagates_validation_errors(predictor: SymptomPredictor) -> None:
    """Empty or unsupported symptoms raise SymptomValidationError before inference."""
    with pytest.raises(SymptomValidationError):
        predictor.predict([])

    with pytest.raises(SymptomValidationError):
        predictor.predict(["invalid_symptom_xyz"])


def test_invalid_model_probabilities_raise_prediction_error(
    predictor: SymptomPredictor,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Invalid NaN probabilities from predict_proba trigger PredictionError."""

    def _bad_proba(_df):
        return np.full((1, len(predictor.class_labels)), np.nan)

    monkeypatch.setattr(predictor._model, "predict_proba", _bad_proba)
    with pytest.raises(PredictionError, match="non-finite"):
        predictor.predict(["Fever"])
