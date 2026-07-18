"""Pydantic request / response models for the prediction API.

The field bounds mirror the semantics of the UCI Cleveland dataset so that
obvious bad inputs (negative age, out-of-range chest-pain code, ...) get
rejected by FastAPI *before* they reach the model.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class Patient(BaseModel):
    """One patient's clinical features."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "age": 63, "sex": 1, "cp": 3, "trestbps": 145, "chol": 233,
                "fbs": 1, "restecg": 2, "thalach": 150, "exang": 0,
                "oldpeak": 2.3, "slope": 3, "ca": 0, "thal": 6,
            }
        }
    )

    age: int = Field(ge=1, le=120, description="Age in years")
    sex: Literal[0, 1] = Field(description="0 = female, 1 = male")
    cp: Literal[1, 2, 3, 4] = Field(description="Chest pain type (1-4)")
    trestbps: int = Field(ge=50, le=260, description="Resting blood pressure (mm Hg)")
    chol: int = Field(ge=100, le=700, description="Serum cholesterol (mg/dl)")
    fbs: Literal[0, 1] = Field(description="Fasting blood sugar > 120 mg/dl")
    restecg: Literal[0, 1, 2] = Field(description="Resting ECG results (0-2)")
    thalach: int = Field(ge=60, le=250, description="Max heart rate achieved")
    exang: Literal[0, 1] = Field(description="Exercise-induced angina")
    oldpeak: float = Field(ge=0.0, le=8.0, description="ST depression by exercise")
    slope: Literal[1, 2, 3] = Field(description="Slope of ST segment (1-3)")
    ca: Literal[0, 1, 2, 3] = Field(description="# major vessels coloured by fluoroscopy")
    thal: Literal[3, 6, 7] = Field(
        description="Thalassemia: 3 = normal, 6 = fixed defect, 7 = reversible"
    )


class PredictionResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    prediction: Literal[0, 1] = Field(description="0 = no disease, 1 = disease")
    label: Literal["no_disease", "disease"]
    confidence: float = Field(ge=0.0, le=1.0, description="Probability of the predicted class")
    probability_disease: float = Field(ge=0.0, le=1.0)
    model_name: str
    model_version: str


class ModelInfoResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    model_name: str
    model_version: str
    trained_at_utc: str | None
    python_version: str | None
    metrics: dict[str, float] | None = None


class HealthResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    status: Literal["ok"]
    model_loaded: bool
