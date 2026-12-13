"""Input validation, symptom encoding, and dataset preprocessing for HealthTrack AI."""

from __future__ import annotations

from typing import Iterable, List, Sequence, Tuple

import pandas as pd

from src.config import SYMPTOM_ALIAS_MAP, SYMPTOM_FEATURES, TARGET_COLUMN


class SymptomValidationError(ValueError):
    """Raised when user-supplied symptom inputs fail validation."""


class DatasetValidationError(ValueError):
    """Raised when the symptom dataset fails structural or value validation."""


def normalize_symptom_name(
    symptom: str,
    allowed_features: Sequence[str] = SYMPTOM_FEATURES,
) -> str:
    """Normalize a display name or key into its canonical snake_case feature name.

    Args:
        symptom: User-provided symptom string (e.g. "Sore throat" or "sore_throat").
        allowed_features: Canonical feature keys accepted by the model.

    Returns:
        Canonical feature key present in ``allowed_features``.

    Raises:
        SymptomValidationError: If ``symptom`` is not a non-empty supported symptom.
    """
    if not isinstance(symptom, str):
        raise SymptomValidationError(
            f"Invalid symptom entry type: expected string, got {type(symptom).__name__}."
        )

    cleaned = symptom.strip().lower()
    if not cleaned:
        raise SymptomValidationError("Symptom name cannot be empty.")

    allowed_set = set(allowed_features)
    # Direct match on canonical key or normalized alias
    canonical = SYMPTOM_ALIAS_MAP.get(cleaned, cleaned.replace(" ", "_"))
    if canonical not in allowed_set:
        raise SymptomValidationError(f"Unsupported symptom: '{symptom.strip()}'.")

    return canonical


def validate_selected_symptoms(
    selected_symptoms: Iterable[str] | None,
    allowed_features: Sequence[str] = SYMPTOM_FEATURES,
) -> List[str]:
    """Validate and deduplicate a collection of selected symptoms.

    Args:
        selected_symptoms: Iterable of symptom names or keys.
        allowed_features: Canonical feature keys accepted by the model.

    Returns:
        Deduplicated list of canonical symptom keys in selection order.

    Raises:
        SymptomValidationError: If input is missing, empty, wrong type, or contains
            unsupported symptoms.
    """
    if selected_symptoms is None:
        raise SymptomValidationError(
            "Please select at least one symptom before running an assessment."
        )

    if isinstance(selected_symptoms, (str, bytes)):
        raise SymptomValidationError(
            "Selected symptoms must be provided as a list or collection of symptom names."
        )

    try:
        items = list(selected_symptoms)
    except TypeError as exc:
        raise SymptomValidationError(
            "Selected symptoms must be an iterable collection of symptom names."
        ) from exc

    if not items:
        raise SymptomValidationError(
            "Please select at least one symptom before running an assessment."
        )

    canonical_symptoms: List[str] = []
    unsupported: List[str] = []
    seen = set()

    for item in items:
        try:
            canonical = normalize_symptom_name(item, allowed_features=allowed_features)
        except SymptomValidationError:
            unsupported.append(str(item))
            continue

        if canonical not in seen:
            seen.add(canonical)
            canonical_symptoms.append(canonical)

    if unsupported:
        joined = ", ".join(unsupported)
        raise SymptomValidationError(f"Unsupported symptom(s) provided: {joined}.")

    if not canonical_symptoms:
        raise SymptomValidationError(
            "Please select at least one symptom before running an assessment."
        )

    return canonical_symptoms


def encode_symptoms(
    selected_symptoms: Iterable[str] | None,
    feature_order: Sequence[str] = SYMPTOM_FEATURES,
) -> pd.DataFrame:
    """Convert validated symptom selections into a 1-row binary DataFrame.

    Args:
        selected_symptoms: Collection of user-selected symptom names or keys.
        feature_order: Exact ordered feature columns expected by the trained model.

    Returns:
        Single-row DataFrame with integer 0/1 columns matching ``feature_order``.

    Raises:
        SymptomValidationError: If symptom validation or encoding dimensions fail.
    """
    if not feature_order:
        raise SymptomValidationError("Model feature list cannot be empty.")

    canonical_symptoms = validate_selected_symptoms(
        selected_symptoms,
        allowed_features=feature_order,
    )
    active_set = set(canonical_symptoms)

    row = {feature: (1 if feature in active_set else 0) for feature in feature_order}
    encoded_df = pd.DataFrame([row], columns=list(feature_order), dtype=int)

    if encoded_df.shape != (1, len(feature_order)):
        raise SymptomValidationError(
            f"Encoded feature matrix has invalid shape {encoded_df.shape}."
        )

    return encoded_df


def validate_dataset(
    df: pd.DataFrame,
    expected_features: Sequence[str] = SYMPTOM_FEATURES,
    target_column: str = TARGET_COLUMN,
) -> None:
    """Validate structure, types, binary encoding, and labels of a symptom dataset.

    Args:
        df: Loaded dataset DataFrame.
        expected_features: Required binary symptom feature columns.
        target_column: Name of the target condition label column.

    Raises:
        DatasetValidationError: If any structural or value check fails.
    """
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        raise DatasetValidationError("Dataset is empty or invalid.")

    required_columns = list(expected_features) + [target_column]
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        raise DatasetValidationError(
            f"Dataset is missing required column(s): {', '.join(missing_columns)}."
        )

    if df[required_columns].isnull().any().any():
        raise DatasetValidationError("Dataset contains missing or null values.")

    for feature in expected_features:
        unique_values = set(df[feature].unique().tolist())
        if not unique_values.issubset({0, 1}):
            raise DatasetValidationError(
                f"Feature '{feature}' must contain only binary values (0 or 1); "
                f"found {sorted(unique_values)}."
            )

    target_values = df[target_column].astype(str).str.strip()
    if (target_values == "").any():
        raise DatasetValidationError("Target column contains empty condition labels.")

    if target_values.nunique() < 2:
        raise DatasetValidationError(
            "Dataset must contain at least 2 distinct condition classes."
        )


def prepare_features_and_target(
    df: pd.DataFrame,
    feature_columns: Sequence[str] = SYMPTOM_FEATURES,
    target_column: str = TARGET_COLUMN,
) -> Tuple[pd.DataFrame, pd.Series]:
    """Validate the dataset and extract ordered feature matrix X and target vector y."""
    validate_dataset(
        df,
        expected_features=feature_columns,
        target_column=target_column,
    )
    X = df[list(feature_columns)].astype(int)
    y = df[target_column].astype(str).str.strip()
    return X, y
