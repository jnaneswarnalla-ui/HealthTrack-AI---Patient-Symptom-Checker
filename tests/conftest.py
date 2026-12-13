"""Shared Pytest fixtures for HealthTrack AI tests."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import pandas as pd
import pytest

from src.config import RANDOM_SEED, SYMPTOM_FEATURES
from src.data_generator import generate_synthetic_dataset, save_dataset
from src.predictor import SymptomPredictor
from src.train_model import train_and_evaluate


@pytest.fixture(scope="session")
def synthetic_df() -> pd.DataFrame:
    """Return a deterministic synthetic dataset for testing."""
    return generate_synthetic_dataset(samples_per_condition=25, seed=RANDOM_SEED)


@pytest.fixture(scope="session")
def trained_artifacts(tmp_path_factory: pytest.TempPathFactory) -> Tuple[Path, Path, Path]:
    """Train a temporary model artifact and evaluation report once per test session."""
    temp_dir = tmp_path_factory.mktemp("healthtrack_ml")
    dataset_path = temp_dir / "test_symptoms.csv"
    model_path = temp_dir / "test_model.joblib"
    report_path = temp_dir / "test_eval.json"

    df = generate_synthetic_dataset(samples_per_condition=30, seed=RANDOM_SEED)
    save_dataset(df, output_path=dataset_path)

    train_and_evaluate(
        dataset_path=dataset_path,
        model_path=model_path,
        report_path=report_path,
        force_regenerate_data=False,
        seed=RANDOM_SEED,
        test_size=0.20,
    )
    return dataset_path, model_path, report_path


@pytest.fixture()
def predictor(trained_artifacts: Tuple[Path, Path, Path]) -> SymptomPredictor:
    """Return a loaded SymptomPredictor backed by the session test model."""
    _, model_path, _ = trained_artifacts
    service = SymptomPredictor(model_path=model_path)
    service.load_model()
    return service


@pytest.fixture()
def all_symptom_keys() -> list[str]:
    """Return canonical list of supported symptom feature keys."""
    return list(SYMPTOM_FEATURES)
