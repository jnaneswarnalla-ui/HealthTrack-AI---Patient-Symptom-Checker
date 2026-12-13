"""Central configuration, constants, symptom definitions, and disclaimers for HealthTrack AI."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

# ---------------------------------------------------------------------------
# Project Paths
# ---------------------------------------------------------------------------
BASE_DIR: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = BASE_DIR / "data"
DATASET_PATH: Path = DATA_DIR / "symptoms_dataset.csv"
MODELS_DIR: Path = BASE_DIR / "models"
MODEL_PATH: Path = MODELS_DIR / "symptom_classifier.joblib"
REPORTS_DIR: Path = BASE_DIR / "reports"
EVALUATION_REPORT_PATH: Path = REPORTS_DIR / "model_evaluation.json"
ASSETS_DIR: Path = BASE_DIR / "assets"
STYLES_PATH: Path = ASSETS_DIR / "styles.css"

# ---------------------------------------------------------------------------
# Application & ML Configuration
# ---------------------------------------------------------------------------
APP_TITLE: str = "HealthTrack AI"
APP_TAGLINE: str = "Understand your symptoms. Take informed next steps."
MODEL_VERSION: str = "1.0.0"
MODEL_ALGORITHM_NAME: str = "Random Forest Classifier (Scikit-learn)"
RANDOM_SEED: int = 42
TEST_SIZE: float = 0.20
SAMPLES_PER_CONDITION: int = 75  # 75 * 12 = 900 synthetic records
TARGET_COLUMN: str = "condition"

# Inference configuration
MIN_CONFIDENCE_THRESHOLD: float = 0.20
TOP_N_PREDICTIONS: int = 3

# ---------------------------------------------------------------------------
# Color Palette (UI Design System)
# ---------------------------------------------------------------------------
COLORS: Dict[str, str] = {
    "primary": "#2563EB",
    "secondary": "#0F766E",
    "background": "#F8FAFC",
    "card": "#FFFFFF",
    "text": "#1E293B",
    "muted": "#64748B",
    "warning": "#F59E0B",
    "danger": "#DC2626",
}

# ---------------------------------------------------------------------------
# Symptom Definitions (20 binary features organized into 5 clinical-style groups)
# ---------------------------------------------------------------------------
SYMPTOM_CATEGORIES: Dict[str, List[str]] = {
    "General": [
        "fever",
        "fatigue",
        "weakness",
        "chills",
    ],
    "Respiratory": [
        "cough",
        "sore_throat",
        "shortness_of_breath",
        "runny_nose",
    ],
    "Digestive": [
        "nausea",
        "vomiting",
        "diarrhea",
        "abdominal_pain",
    ],
    "Neurological": [
        "headache",
        "dizziness",
        "loss_of_balance",
    ],
    "Other": [
        "chest_pain",
        "joint_pain",
        "muscle_pain",
        "skin_rash",
        "loss_of_appetite",
    ],
}

# Canonical ordered feature list used across data generation, training, and inference
SYMPTOM_FEATURES: List[str] = [
    symptom
    for category_symptoms in SYMPTOM_CATEGORIES.values()
    for symptom in category_symptoms
]

SYMPTOM_DISPLAY_NAMES: Dict[str, str] = {
    "fever": "Fever",
    "fatigue": "Fatigue",
    "weakness": "Weakness",
    "chills": "Chills",
    "cough": "Cough",
    "sore_throat": "Sore throat",
    "shortness_of_breath": "Shortness of breath",
    "runny_nose": "Runny nose",
    "nausea": "Nausea",
    "vomiting": "Vomiting",
    "diarrhea": "Diarrhea",
    "abdominal_pain": "Abdominal pain",
    "headache": "Headache",
    "dizziness": "Dizziness",
    "loss_of_balance": "Loss of balance",
    "chest_pain": "Chest pain",
    "joint_pain": "Joint pain",
    "muscle_pain": "Muscle pain",
    "skin_rash": "Skin rash",
    "loss_of_appetite": "Loss of appetite",
}

# Maps lowercase display names and canonical keys -> canonical feature key
SYMPTOM_ALIAS_MAP: Dict[str, str] = {}
for _key, _display in SYMPTOM_DISPLAY_NAMES.items():
    SYMPTOM_ALIAS_MAP[_key.lower()] = _key
    SYMPTOM_ALIAS_MAP[_display.lower()] = _key
    SYMPTOM_ALIAS_MAP[_display.lower().replace(" ", "_")] = _key

DURATION_OPTIONS: List[str] = [
    "Less than 24 hours",
    "1–3 days",
    "4–7 days",
    "More than 1 week",
    "Prefer not to say",
]

# ---------------------------------------------------------------------------
# Synthetic Condition Descriptions (Illustrative / Educational Only)
# ---------------------------------------------------------------------------
CONDITION_DESCRIPTIONS: Dict[str, str] = {
    "Common Cold": (
        "In this synthetic demonstration dataset, Common Cold is associated with mild "
        "upper-respiratory patterns such as runny nose, sore throat, and cough. "
        "Consult a healthcare provider for personalized medical guidance."
    ),
    "Influenza": (
        "In this synthetic demonstration dataset, Influenza represents an acute systemic "
        "and respiratory pattern combining fever, chills, muscle aches, fatigue, and cough. "
        "Consult a healthcare provider for an accurate clinical evaluation."
    ),
    "Migraine": (
        "In this synthetic demonstration dataset, Migraine is modeled around pronounced "
        "headache paired with dizziness, nausea, or balance disturbance. "
        "Seek medical advice for persistent or severe neurological symptoms."
    ),
    "Gastroenteritis": (
        "In this synthetic demonstration dataset, Gastroenteritis reflects digestive tract "
        "discomfort involving diarrhea, abdominal pain, nausea, and reduced appetite. "
        "Stay hydrated and consult a clinician if symptoms persist or worsen."
    ),
    "Allergic Rhinitis": (
        "In this synthetic demonstration dataset, Allergic Rhinitis captures non-febrile "
        "nasal and upper-airway irritation such as runny nose, mild cough, or skin sensitivity. "
        "A clinician or allergist can evaluate potential triggers."
    ),
    "Tension Headache": (
        "In this synthetic demonstration dataset, Tension Headache associates recurring head "
        "discomfort with fatigue and muscular tension without systemic fever or nausea. "
        "Speak with a medical professional if headaches interfere with daily activities."
    ),
    "Sinusitis": (
        "In this synthetic demonstration dataset, Sinusitis models overlapping nasal congestion, "
        "headache, sore throat, and fatigue. "
        "Consult a healthcare professional for evaluation of prolonged sinus symptoms."
    ),
    "Bronchitis": (
        "In this synthetic demonstration dataset, Bronchitis highlights lower-respiratory "
        "patterns including persistent cough, shortness of breath, and chest discomfort. "
        "Seek prompt medical care for breathing difficulty or chest pain."
    ),
    "Food Poisoning": (
        "In this synthetic demonstration dataset, Food Poisoning emphasizes rapid digestive "
        "distress with vomiting, nausea, diarrhea, abdominal cramps, and chills. "
        "Seek medical care if unable to keep fluids down or experiencing severe pain."
    ),
    "Urinary Tract Infection": (
        "In this synthetic demonstration dataset, Urinary Tract Infection is represented by "
        "lower abdominal discomfort alongside fever, chills, and general weakness. "
        "A healthcare provider can perform proper clinical testing if suspected."
    ),
    "Dermatitis": (
        "In this synthetic demonstration dataset, Dermatitis centers primarily on skin rash "
        "with occasional mild fatigue or joint discomfort. "
        "Consult a clinician or dermatologist for skin changes or persistent rashes."
    ),
    "Viral Fever": (
        "In this synthetic demonstration dataset, Viral Fever models systemic febrile patterns "
        "including elevated fever, chills, weakness, joint pain, and loss of appetite. "
        "Always consult a healthcare professional for high or prolonged fevers."
    ),
}

CONDITION_LABELS: List[str] = list(CONDITION_DESCRIPTIONS.keys())

# ---------------------------------------------------------------------------
# Healthcare Disclaimers
# ---------------------------------------------------------------------------
SIDEBAR_DISCLAIMER: str = (
    "Educational demo using synthetic data only. Not a medical device or clinical "
    "diagnostic tool. Always consult a qualified healthcare professional."
)

MAIN_DISCLAIMER: str = (
    "Important Medical Disclaimer: HealthTrack AI is an educational machine learning "
    "demonstration trained exclusively on synthetic mock data. Predictions are experimental "
    "pattern matches, NOT medical diagnoses, and confidence scores are NOT clinically "
    "validated probabilities. Always consult a qualified healthcare professional for "
    "medical advice, diagnosis, or treatment."
)

EMERGENCY_DISCLAIMER: str = (
    "If you are experiencing severe or life-threatening symptoms (such as severe chest pain, "
    "difficulty breathing, sudden confusion, or loss of consciousness), seek emergency "
    "medical attention immediately."
)

EXPORT_DISCLAIMER: str = (
    "EDUCATIONAL USE ONLY: Generated by HealthTrack AI using a machine learning model "
    "trained on synthetic mock data. Results are not a medical diagnosis, and confidence "
    "scores are experimental model outputs, not clinically validated probabilities. "
    "Consult a qualified healthcare professional."
)
