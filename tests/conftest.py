"""Shared pytest fixtures.

We deliberately train a *small* pipeline once per test session so that the
API tests hit a real fitted model without pulling in the joblib artefact
produced by the CLI training run. This keeps CI hermetic.
"""

from __future__ import annotations

import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.data import features_and_target, load_clean
from src.preprocess import build_preprocessor


@pytest.fixture(scope="session")
def clean_df() -> pd.DataFrame:
    return load_clean()


@pytest.fixture(scope="session")
def fitted_pipeline(clean_df) -> Pipeline:
    """A tiny, fast pipeline for API + preprocess tests."""
    X, y = features_and_target(clean_df)
    pipe = Pipeline(
        steps=[
            ("preprocess", build_preprocessor()),
            ("model", LogisticRegression(max_iter=500, solver="liblinear")),
        ]
    )
    pipe.fit(X, y)
    return pipe
