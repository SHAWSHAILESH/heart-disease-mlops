"""Central configuration: paths, columns, constants.

Keeping every path in a single module makes the code portable between
laptop, Docker container and Kubernetes pod (all three set ``PROJECT_ROOT``
differently) and keeps notebooks + scripts + API in sync.
"""

from __future__ import annotations

import os
from pathlib import Path

# Repository root can be overridden by the container/k8s deployment.
PROJECT_ROOT: Path = Path(os.environ.get("PROJECT_ROOT", Path(__file__).resolve().parents[1]))

DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DIR: Path = DATA_DIR / "raw"
PROCESSED_DIR: Path = DATA_DIR / "processed"
MODELS_DIR: Path = PROJECT_ROOT / "models"
DOCS_DIR: Path = PROJECT_ROOT / "docs"

for _p in (RAW_DIR, PROCESSED_DIR, MODELS_DIR):
    _p.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Dataset schema (UCI Heart Disease processed.cleveland.data)
# ---------------------------------------------------------------------------
FEATURE_COLUMNS: list[str] = [
    "age",
    "sex",
    "cp",         # chest-pain type (1-4)
    "trestbps",   # resting blood pressure (mm Hg)
    "chol",       # serum cholesterol (mg/dl)
    "fbs",        # fasting blood sugar > 120 mg/dl (0/1)
    "restecg",    # resting ECG results (0-2)
    "thalach",    # max heart rate achieved
    "exang",      # exercise-induced angina (0/1)
    "oldpeak",    # ST depression induced by exercise
    "slope",      # slope of peak exercise ST segment (1-3)
    "ca",         # # major vessels coloured by fluoroscopy (0-3)
    "thal",       # thalassemia (3 = normal, 6 = fixed, 7 = reversible)
]
TARGET_COLUMN: str = "target"
ALL_COLUMNS: list[str] = FEATURE_COLUMNS + [TARGET_COLUMN]

# Split by role in the pipeline – numeric vs categorical.
NUMERIC_FEATURES: list[str] = ["age", "trestbps", "chol", "thalach", "oldpeak"]
CATEGORICAL_FEATURES: list[str] = [
    "sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal",
]

# ---------------------------------------------------------------------------
# MLflow
# ---------------------------------------------------------------------------
MLFLOW_TRACKING_URI: str = os.environ.get(
    "MLFLOW_TRACKING_URI",
    f"sqlite:///{PROJECT_ROOT / 'mlflow.db'}",
)
MLFLOW_EXPERIMENT_NAME: str = os.environ.get(
    "MLFLOW_EXPERIMENT_NAME",
    "heart-disease-classification",
)

# ---------------------------------------------------------------------------
# Training / model
# ---------------------------------------------------------------------------
RANDOM_SEED: int = 42
TEST_SIZE: float = 0.20
CV_FOLDS: int = 5

MODEL_ARTIFACT_NAME: str = "heart_disease_pipeline.joblib"
MODEL_META_NAME: str = "heart_disease_pipeline.meta.json"
MODEL_ARTIFACT_PATH: Path = MODELS_DIR / MODEL_ARTIFACT_NAME
MODEL_META_PATH: Path = MODELS_DIR / MODEL_META_NAME
