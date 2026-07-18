"""Tests for the data-loading & cleaning module."""

from __future__ import annotations

import pandas as pd

from src.config import ALL_COLUMNS, TARGET_COLUMN
from src.data import basic_stats, clean, features_and_target, load_clean, load_raw


def test_raw_has_expected_shape() -> None:
    df = load_raw()
    # UCI Cleveland has 303 rows and 14 columns (13 features + target).
    assert df.shape[1] == len(ALL_COLUMNS)
    assert len(df) == 303


def test_clean_removes_missing_and_binarises_target() -> None:
    raw = load_raw()
    cleaned = clean(raw)

    # After cleaning, no NaNs must remain.
    assert cleaned.isna().sum().sum() == 0
    # Target must be strictly binary.
    assert set(cleaned[TARGET_COLUMN].unique()).issubset({0, 1})


def test_features_and_target_alignment() -> None:
    df = load_clean()
    X, y = features_and_target(df)
    assert len(X) == len(y)
    assert TARGET_COLUMN not in X.columns
    assert list(X.dtypes.apply(lambda d: pd.api.types.is_numeric_dtype(d))) == [True] * X.shape[1]


def test_basic_stats_shape() -> None:
    stats = basic_stats(load_clean())
    assert stats["n_rows"] > 0
    assert stats["n_features"] == 13
    assert 0.0 < stats["positive_rate"] < 1.0
