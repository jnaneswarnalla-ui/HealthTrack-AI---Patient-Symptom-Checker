"""Tests for synthetic dataset generation, validation, and binary encoding."""

from __future__ import annotations

import pandas as pd
import pytest

from src.config import CONDITION_LABELS, RANDOM_SEED, SYMPTOM_FEATURES, TARGET_COLUMN
from src.data_generator import generate_synthetic_dataset
from src.preprocessing import (
    DatasetValidationError,
    encode_symptoms,
    normalize_symptom_name,
    prepare_features_and_target,
    validate_dataset,
)


def test_dataset_generation_reproducibility() -> None:
    """Generating with the same fixed seed produces identical datasets."""
    df_a = generate_synthetic_dataset(samples_per_condition=20, seed=RANDOM_SEED)
    df_b = generate_synthetic_dataset(samples_per_condition=20, seed=RANDOM_SEED)
    pd.testing.assert_frame_equal(df_a, df_b)


def test_dataset_structure_and_binary_values(synthetic_df: pd.DataFrame) -> None:
    """Generated dataset has expected columns, binary values, and all condition labels."""
    expected_columns = SYMPTOM_FEATURES + [TARGET_COLUMN]
    assert list(synthetic_df.columns) == expected_columns
    assert not synthetic_df.isnull().any().any()

    # Verify binary 0/1 values and at least one active symptom per row
    feature_frame = synthetic_df[SYMPTOM_FEATURES]
    assert set(feature_frame.to_numpy().ravel().tolist()).issubset({0, 1})
    assert (feature_frame.sum(axis=1) >= 1).all()

    assert set(synthetic_df[TARGET_COLUMN].unique()) == set(CONDITION_LABELS)
    assert len(synthetic_df) == 25 * len(CONDITION_LABELS)


def test_dataset_validation_rejects_invalid_structures(synthetic_df: pd.DataFrame) -> None:
    """Dataset validator raises DatasetValidationError on missing columns or non-binary data."""
    with pytest.raises(DatasetValidationError, match="empty"):
        validate_dataset(pd.DataFrame())

    missing_col_df = synthetic_df.drop(columns=["fever"])
    with pytest.raises(DatasetValidationError, match="missing required column"):
        validate_dataset(missing_col_df)

    bad_val_df = synthetic_df.copy()
    bad_val_df.loc[0, "cough"] = 2
    with pytest.raises(DatasetValidationError, match="binary values"):
        validate_dataset(bad_val_df)

    null_df = synthetic_df.copy()
    null_df.loc[0, "headache"] = None
    with pytest.raises(DatasetValidationError, match="missing or null"):
        validate_dataset(null_df)


def test_prepare_features_and_target_returns_ordered_columns(synthetic_df: pd.DataFrame) -> None:
    """Feature extraction preserves exact canonical feature order."""
    shuffled_cols = list(reversed(SYMPTOM_FEATURES)) + [TARGET_COLUMN]
    reordered_df = synthetic_df[shuffled_cols]
    X, y = prepare_features_and_target(reordered_df)

    assert list(X.columns) == SYMPTOM_FEATURES
    assert len(X) == len(y) == len(synthetic_df)


def test_symptom_normalization_and_binary_encoding() -> None:
    """Selected display names and keys encode into exact 1-row binary vectors."""
    assert normalize_symptom_name("  Shortness of breath ") == "shortness_of_breath"
    assert normalize_symptom_name("FEVER") == "fever"

    encoded = encode_symptoms(["Fever", "sore_throat", "Headache"])
    assert encoded.shape == (1, len(SYMPTOM_FEATURES))
    assert list(encoded.columns) == SYMPTOM_FEATURES
    assert int(encoded.iloc[0]["fever"]) == 1
    assert int(encoded.iloc[0]["sore_throat"]) == 1
    assert int(encoded.iloc[0]["headache"]) == 1
    assert int(encoded.sum(axis=1).iloc[0]) == 3
