"""Reproducible ML training and evaluation pipeline for HealthTrack AI.

Run via:
    python -m src.train_model
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Tuple

import joblib
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

from src.config import (
    DATASET_PATH,
    EVALUATION_REPORT_PATH,
    MODEL_ALGORITHM_NAME,
    MODEL_PATH,
    MODEL_VERSION,
    RANDOM_SEED,
    SAMPLES_PER_CONDITION,
    SYMPTOM_FEATURES,
    TARGET_COLUMN,
    TEST_SIZE,
)
from src.data_generator import generate_and_save_dataset
from src.preprocessing import DatasetValidationError, prepare_features_and_target

logger = logging.getLogger(__name__)

MODEL_LIMITATIONS = [
    "Trained exclusively on synthetic mock data; symptom-condition patterns are illustrative only.",
    "Performance metrics on synthetic data do not reflect real-world clinical accuracy or validity.",
    "Outputs from predict_proba() are experimental model confidence scores, not calibrated medical probabilities.",
    "Does not model symptom severity, temporal progression, patient age, medical history, or comorbidities.",
    "Cannot diagnose medical conditions or replace evaluation by a qualified healthcare professional.",
]


def load_or_generate_dataset(
    dataset_path: Path = DATASET_PATH,
    force_regenerate: bool = False,
) -> pd.DataFrame:
    """Load an existing CSV dataset or generate a fresh synthetic dataset."""
    if dataset_path.exists() and not force_regenerate:
        logger.info("Loading existing dataset from %s", dataset_path)
        try:
            df = pd.read_csv(dataset_path)
        except Exception as exc:
            raise DatasetValidationError(
                f"Failed to read dataset from {dataset_path}: {exc}"
            ) from exc
        return df

    logger.info("Generating synthetic dataset at %s", dataset_path)
    return generate_and_save_dataset(
        output_path=dataset_path,
        samples_per_condition=SAMPLES_PER_CONDITION,
        seed=RANDOM_SEED,
    )


def build_classifier(seed: int = RANDOM_SEED) -> RandomForestClassifier:
    """Instantiate the multi-class Random Forest classifier."""
    return RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=seed,
        n_jobs=-1,
    )


def train_and_evaluate(
    dataset_path: Path = DATASET_PATH,
    model_path: Path = MODEL_PATH,
    report_path: Path = EVALUATION_REPORT_PATH,
    force_regenerate_data: bool = False,
    seed: int = RANDOM_SEED,
    test_size: float = TEST_SIZE,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Run the full training, evaluation, and artifact persistence pipeline.

    Returns:
        Tuple of (model_artifact_dict, evaluation_report_dict).
    """
    df = load_or_generate_dataset(
        dataset_path=dataset_path,
        force_regenerate=force_regenerate_data,
    )
    X, y = prepare_features_and_target(
        df,
        feature_columns=SYMPTOM_FEATURES,
        target_column=TARGET_COLUMN,
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=seed,
        stratify=y,
    )

    classifier = build_classifier(seed=seed)
    classifier.fit(X_train, y_train)

    y_pred = classifier.predict(X_test)
    class_labels = [str(label) for label in classifier.classes_.tolist()]

    accuracy = float(accuracy_score(y_test, y_pred))
    macro_precision = float(
        precision_score(y_test, y_pred, average="macro", zero_division=0)
    )
    macro_recall = float(
        recall_score(y_test, y_pred, average="macro", zero_division=0)
    )
    macro_f1 = float(f1_score(y_test, y_pred, average="macro", zero_division=0))

    cm = confusion_matrix(y_test, y_pred, labels=class_labels).tolist()
    report_dict = classification_report(
        y_test,
        y_pred,
        labels=class_labels,
        output_dict=True,
        zero_division=0,
    )
    report_text = classification_report(
        y_test,
        y_pred,
        labels=class_labels,
        zero_division=0,
    )

    feature_importances = {
        feature: round(float(importance), 6)
        for feature, importance in sorted(
            zip(SYMPTOM_FEATURES, classifier.feature_importances_),
            key=lambda item: item[1],
            reverse=True,
        )
    }

    trained_at = datetime.now(timezone.utc).isoformat()
    metrics_summary = {
        "accuracy": round(accuracy, 4),
        "macro_precision": round(macro_precision, 4),
        "macro_recall": round(macro_recall, 4),
        "macro_f1": round(macro_f1, 4),
    }

    model_artifact: Dict[str, Any] = {
        "model": classifier,
        "feature_names": list(SYMPTOM_FEATURES),
        "class_labels": class_labels,
        "model_version": MODEL_VERSION,
        "algorithm": MODEL_ALGORITHM_NAME,
        "sklearn_version": sklearn.__version__,
        "trained_at": trained_at,
        "random_seed": seed,
        "metrics_summary": metrics_summary,
    }

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model_artifact, model_path)
    logger.info("Saved trained model artifact to %s", model_path)

    evaluation_report: Dict[str, Any] = {
        "model_version": MODEL_VERSION,
        "algorithm": MODEL_ALGORITHM_NAME,
        "trained_at": trained_at,
        "random_seed": seed,
        "test_size": test_size,
        "dataset_summary": {
            "dataset_path": str(dataset_path.name),
            "total_records": int(len(df)),
            "train_records": int(len(X_train)),
            "test_records": int(len(X_test)),
            "num_features": int(len(SYMPTOM_FEATURES)),
            "num_classes": int(len(class_labels)),
            "class_distribution": {
                str(k): int(v) for k, v in y.value_counts().sort_index().items()
            },
        },
        "metrics": metrics_summary,
        "class_labels": class_labels,
        "feature_names": list(SYMPTOM_FEATURES),
        "feature_importances": feature_importances,
        "confusion_matrix": cm,
        "classification_report": report_dict,
        "classification_report_text": report_text,
        "limitations": MODEL_LIMITATIONS,
        "disclaimer": (
            "Synthetic dataset evaluation only. Metrics do not represent clinical "
            "diagnostic performance."
        ),
    }

    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("w", encoding="utf-8") as fh:
        json.dump(evaluation_report, fh, indent=2)
    logger.info("Saved evaluation report to %s", report_path)

    return model_artifact, evaluation_report


def print_training_summary(report: Dict[str, Any]) -> None:
    """Print a concise human-readable training and evaluation summary."""
    summary = report["dataset_summary"]
    metrics = report["metrics"]
    print("\n" + "=" * 64)
    print("HealthTrack AI — Model Training & Evaluation Summary")
    print("=" * 64)
    print(f"Algorithm       : {report['algorithm']} (v{report['model_version']})")
    print(f"Random Seed     : {report['random_seed']}")
    print(
        f"Dataset Split   : {summary['total_records']} total "
        f"({summary['train_records']} train / {summary['test_records']} test)"
    )
    print(
        f"Features/Classes: {summary['num_features']} binary symptoms / "
        f"{summary['num_classes']} synthetic conditions"
    )
    print("-" * 64)
    print(f"Accuracy        : {metrics['accuracy']:.4f}")
    print(f"Macro Precision : {metrics['macro_precision']:.4f}")
    print(f"Macro Recall    : {metrics['macro_recall']:.4f}")
    print(f"Macro F1-Score  : {metrics['macro_f1']:.4f}")
    print("-" * 64)
    print("Per-Class Classification Report (Test Split):")
    print(report["classification_report_text"])
    print("NOTICE: Evaluation is performed on synthetic mock data only and does not")
    print("indicate real-world medical accuracy.")
    print("=" * 64 + "\n")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    _, eval_report = train_and_evaluate(force_regenerate_data=True)
    print_training_summary(eval_report)
