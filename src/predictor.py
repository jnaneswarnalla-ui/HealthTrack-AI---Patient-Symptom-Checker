"""Symptom prediction service and export formatting for HealthTrack AI.

Loads the persisted Scikit-learn classifier, validates user symptom inputs,
generates top-N experimental confidence scores, and handles edge cases cleanly.
"""

from __future__ import annotations

import csv
import io
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

import joblib
import numpy as np

from src.config import (
    CONDITION_DESCRIPTIONS,
    EXPORT_DISCLAIMER,
    MAIN_DISCLAIMER,
    MIN_CONFIDENCE_THRESHOLD,
    MODEL_PATH,
    MODEL_VERSION,
    SYMPTOM_DISPLAY_NAMES,
    TOP_N_PREDICTIONS,
)
from src.preprocessing import (
    SymptomValidationError,
    encode_symptoms,
    validate_selected_symptoms,
)

logger = logging.getLogger(__name__)


class ModelLoadError(RuntimeError):
    """Raised when the trained model artifact is missing, unreadable, or invalid."""


class PredictionError(RuntimeError):
    """Raised when model inference fails or produces invalid probability outputs."""


class SymptomPredictor:
    """Service class that encapsulates model loading and symptom inference."""

    def __init__(
        self,
        model_path: Path = MODEL_PATH,
        min_confidence_threshold: float = MIN_CONFIDENCE_THRESHOLD,
        top_n: int = TOP_N_PREDICTIONS,
    ) -> None:
        if not 0.0 <= min_confidence_threshold <= 1.0:
            raise ValueError("min_confidence_threshold must be between 0.0 and 1.0.")
        if top_n <= 0:
            raise ValueError("top_n must be a positive integer.")

        self.model_path: Path = Path(model_path)
        self.min_confidence_threshold: float = float(min_confidence_threshold)
        self.top_n: int = int(top_n)

        self._artifact: Optional[Dict[str, Any]] = None
        self._model: Any = None
        self.feature_names: List[str] = []
        self.class_labels: List[str] = []
        self.model_version: str = MODEL_VERSION

    @property
    def is_loaded(self) -> bool:
        """Return True when a valid model artifact has been loaded."""
        return self._model is not None and bool(self.feature_names) and bool(self.class_labels)

    def load_model(self) -> Dict[str, Any]:
        """Load and validate the Joblib-serialized model artifact."""
        if not self.model_path.exists():
            logger.error("Trained model artifact not found at %s", self.model_path)
            raise ModelLoadError(
                "The trained symptom model file is missing. "
                "Please run `python -m src.train_model` to generate it."
            )

        try:
            artifact = joblib.load(self.model_path)
        except Exception as exc:
            logger.exception("Failed to deserialize model artifact at %s", self.model_path)
            raise ModelLoadError(
                "The saved symptom model file appears corrupted or incompatible. "
                "Please retrain the model using `python -m src.train_model`."
            ) from exc

        if not isinstance(artifact, dict):
            raise ModelLoadError("Invalid model artifact format: expected a dictionary bundle.")

        required_keys = {"model", "feature_names", "class_labels"}
        missing_keys = required_keys - set(artifact.keys())
        if missing_keys:
            raise ModelLoadError(
                f"Model artifact is missing required metadata: {', '.join(sorted(missing_keys))}."
            )

        model = artifact["model"]
        feature_names = list(artifact["feature_names"])
        class_labels = [str(label) for label in artifact["class_labels"]]

        if not hasattr(model, "predict_proba"):
            raise ModelLoadError("Loaded model does not support probability estimation (predict_proba).")
        if not feature_names:
            raise ModelLoadError("Loaded model artifact has an empty feature list.")
        if not class_labels:
            raise ModelLoadError("Loaded model artifact has an empty class label list.")

        self._artifact = artifact
        self._model = model
        self.feature_names = feature_names
        self.class_labels = class_labels
        self.model_version = str(artifact.get("model_version", MODEL_VERSION))
        return artifact

    def predict(
        self,
        selected_symptoms: Iterable[str] | None,
        min_confidence_threshold: Optional[float] = None,
        top_n: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Predict top potential synthetic condition matches for selected symptoms.

        Args:
            selected_symptoms: Iterable of user-selected symptoms (display names or keys).
            min_confidence_threshold: Optional override for confidence threshold.
            top_n: Optional override for max number of returned predictions.

        Returns:
            Dictionary containing prediction status, selected symptoms, top sorted
            condition matches with experimental confidence scores, and disclaimers.

        Raises:
            SymptomValidationError: When selected symptoms are empty or unsupported.
            ModelLoadError: When the trained model cannot be loaded.
            PredictionError: When inference fails or yields invalid probabilities.
        """
        threshold = (
            self.min_confidence_threshold
            if min_confidence_threshold is None
            else float(min_confidence_threshold)
        )
        limit = self.top_n if top_n is None else int(top_n)

        if not 0.0 <= threshold <= 1.0:
            raise ValueError("min_confidence_threshold must be between 0.0 and 1.0.")
        if limit <= 0:
            raise ValueError("top_n must be a positive integer.")

        if not self.is_loaded:
            self.load_model()

        canonical_symptoms = validate_selected_symptoms(
            selected_symptoms,
            allowed_features=self.feature_names,
        )
        encoded_df = encode_symptoms(
            canonical_symptoms,
            feature_order=self.feature_names,
        )

        if encoded_df.shape != (1, len(self.feature_names)):
            raise PredictionError(
                f"Feature dimension mismatch: expected (1, {len(self.feature_names)}), "
                f"got {encoded_df.shape}."
            )

        try:
            probabilities = self._model.predict_proba(encoded_df)
        except Exception as exc:
            logger.exception("Model predict_proba failed during inference")
            raise PredictionError(
                "An unexpected error occurred while evaluating symptoms. Please try again."
            ) from exc

        probs_array = np.asarray(probabilities, dtype=float)
        if probs_array.ndim != 2 or probs_array.shape != (1, len(self.class_labels)):
            raise PredictionError(
                f"Invalid prediction output shape {probs_array.shape}; "
                f"expected (1, {len(self.class_labels)})."
            )

        row_probs = probs_array[0]
        if row_probs.size == 0 or not np.all(np.isfinite(row_probs)):
            raise PredictionError("Model returned empty or non-finite confidence scores.")
        if np.any((row_probs < 0.0) | (row_probs > 1.0)):
            raise PredictionError("Model returned confidence scores outside [0.0, 1.0].")

        # Sort descending by experimental model confidence, then alphabetically for determinism
        ranked = sorted(
            zip(self.class_labels, row_probs.tolist()),
            key=lambda item: (-item[1], item[0]),
        )

        filtered = [
            {
                "condition": condition,
                "confidence": round(float(score), 4),
                "confidence_percent": round(float(score) * 100.0, 1),
                "description": CONDITION_DESCRIPTIONS.get(
                    condition,
                    "Synthetic demonstration condition category. Consult a healthcare professional.",
                ),
            }
            for condition, score in ranked
            if float(score) >= threshold
        ][:limit]

        selected_labels = [
            SYMPTOM_DISPLAY_NAMES.get(sym, sym.replace("_", " ").title())
            for sym in canonical_symptoms
        ]

        if not filtered:
            return {
                "status": "no_prediction",
                "has_predictions": False,
                "selected_symptoms": canonical_symptoms,
                "selected_symptom_labels": selected_labels,
                "predictions": [],
                "message": (
                    "The model could not generate a confident synthetic match for the "
                    "selected symptom combination under the current confidence threshold. "
                    "Please review your selections, try adding relevant symptoms, or "
                    "consult a qualified healthcare professional."
                ),
                "model_version": self.model_version,
                "threshold_used": threshold,
                "disclaimer": MAIN_DISCLAIMER,
            }

        return {
            "status": "success",
            "has_predictions": True,
            "selected_symptoms": canonical_symptoms,
            "selected_symptom_labels": selected_labels,
            "predictions": filtered,
            "message": None,
            "model_version": self.model_version,
            "threshold_used": threshold,
            "disclaimer": MAIN_DISCLAIMER,
        }


def build_export_record(
    prediction_result: Dict[str, Any],
    symptom_duration: Optional[str] = None,
    assessed_at: Optional[datetime] = None,
) -> Dict[str, Any]:
    """Create a structured assessment summary dictionary for JSON/CSV download."""
    if not isinstance(prediction_result, dict):
        raise ValueError("Invalid prediction result for export.")

    timestamp = assessed_at or datetime.now(timezone.utc)
    predictions: Sequence[Dict[str, Any]] = prediction_result.get("predictions", [])

    record: Dict[str, Any] = {
        "application": "HealthTrack AI",
        "assessment_timestamp_utc": timestamp.isoformat(),
        "model_version": prediction_result.get("model_version", MODEL_VERSION),
        "selected_symptoms": prediction_result.get("selected_symptom_labels", []),
        "symptom_duration_informational_only": symptom_duration or "Not specified",
        "status": prediction_result.get("status", "unknown"),
        "predicted_conditions": [
            {
                "rank": idx + 1,
                "condition": item["condition"],
                "experimental_confidence_score": item["confidence"],
                "experimental_confidence_percent": item["confidence_percent"],
            }
            for idx, item in enumerate(predictions)
        ],
        "confidence_note": (
            "Confidence scores are experimental model outputs trained on synthetic data, "
            "not clinically validated medical probabilities."
        ),
        "disclaimer": EXPORT_DISCLAIMER,
    }
    return record


def export_results_json(
    prediction_result: Dict[str, Any],
    symptom_duration: Optional[str] = None,
    assessed_at: Optional[datetime] = None,
) -> str:
    """Serialize assessment results to formatted JSON string."""
    record = build_export_record(
        prediction_result=prediction_result,
        symptom_duration=symptom_duration,
        assessed_at=assessed_at,
    )
    return json.dumps(record, indent=2)


def export_results_csv(
    prediction_result: Dict[str, Any],
    symptom_duration: Optional[str] = None,
    assessed_at: Optional[datetime] = None,
) -> str:
    """Serialize assessment results to a flat CSV string."""
    record = build_export_record(
        prediction_result=prediction_result,
        symptom_duration=symptom_duration,
        assessed_at=assessed_at,
    )

    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(
        [
            "assessment_timestamp_utc",
            "model_version",
            "selected_symptoms",
            "symptom_duration_informational_only",
            "rank",
            "predicted_condition",
            "experimental_confidence_score",
            "experimental_confidence_percent",
            "disclaimer",
        ]
    )

    symptoms_joined = "; ".join(record["selected_symptoms"])
    predicted = record["predicted_conditions"]

    if predicted:
        for item in predicted:
            writer.writerow(
                [
                    record["assessment_timestamp_utc"],
                    record["model_version"],
                    symptoms_joined,
                    record["symptom_duration_informational_only"],
                    item["rank"],
                    item["condition"],
                    item["experimental_confidence_score"],
                    item["experimental_confidence_percent"],
                    record["disclaimer"],
                ]
            )
    else:
        writer.writerow(
            [
                record["assessment_timestamp_utc"],
                record["model_version"],
                symptoms_joined,
                record["symptom_duration_informational_only"],
                "",
                "No confident prediction",
                "",
                "",
                record["disclaimer"],
            ]
        )

    return buffer.getvalue()
