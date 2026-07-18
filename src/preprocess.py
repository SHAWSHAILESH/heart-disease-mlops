"""Preprocessing pipeline built entirely with scikit-learn primitives.

The preprocessor is a ``ColumnTransformer`` wrapped in a ``Pipeline`` so it
can be persisted with the estimator (joblib) and re-hydrated at inference
time in the FastAPI service *without* re-implementing any transformation
logic on the serving side. This is the guarantee required by task 4
(Model Packaging & Reproducibility).
"""

from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import CATEGORICAL_FEATURES, NUMERIC_FEATURES


def build_preprocessor() -> ColumnTransformer:
    """Return the fitted-once, reusable feature-engineering block.

    Numeric features:  median imputation + z-score scaling.
    Categorical:       most-frequent imputation + one-hot (dense, drop=None
                       so LR and RF both see the full one-hot expansion).
    """
    numeric_pipeline = Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )


__all__ = ["build_preprocessor"]
