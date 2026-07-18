"""Data loading and cleaning for the UCI Heart Disease (Cleveland) dataset.

The raw files use '?' as the missing-value token and have no header. The
original ``target`` column ranges 0-4 (0 = no disease, 1-4 = disease
severity). For the assignment we frame the task as **binary classification**
so we map any severity >= 1 to 1.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.config import (
    ALL_COLUMNS,
    FEATURE_COLUMNS,
    PROCESSED_DIR,
    RAW_DIR,
    TARGET_COLUMN,
)

CLEVELAND_RAW: Path = RAW_DIR / "processed.cleveland.data"
CLEVELAND_CLEAN: Path = PROCESSED_DIR / "heart_cleveland_clean.csv"


def load_raw(path: Path = CLEVELAND_RAW) -> pd.DataFrame:
    """Read the raw UCI file, applying the correct column names and NA token."""
    if not path.exists():
        raise FileNotFoundError(
            f"Raw dataset not found at {path}. "
            "Run `bash data/download.sh` to fetch it."
        )
    df = pd.read_csv(path, header=None, names=ALL_COLUMNS, na_values="?")
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Return a cleaned copy of the dataset.

    Steps:
        1. Drop duplicate rows (there are none in Cleveland, but we defend).
        2. Coerce every column to numeric (raw file is text because of '?').
        3. Impute missing values with the median (only ``ca`` and ``thal`` have any).
        4. Binarise the target: severity>=1 becomes 1 (disease), 0 otherwise.
        5. Cast categorical-flavour features to ``int`` for downstream OHE.
    """
    df = df.drop_duplicates().copy()

    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Only ca (num major vessels) and thal (thalassemia) have missing values.
    for col in ("ca", "thal"):
        if df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())

    df[TARGET_COLUMN] = (df[TARGET_COLUMN] >= 1).astype(int)

    # Categorical-ish columns are stored as floats in the UCI file – cast so
    # OneHotEncoder produces stable column names later.
    for col in ("sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"):
        df[col] = df[col].astype(int)

    return df


def load_clean(cached: bool = True) -> pd.DataFrame:
    """Return the cleaned dataset, materialising a CSV cache alongside it."""
    if cached and CLEVELAND_CLEAN.exists():
        return pd.read_csv(CLEVELAND_CLEAN)

    df = clean(load_raw())
    CLEVELAND_CLEAN.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(CLEVELAND_CLEAN, index=False)
    return df


def features_and_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Split a cleaned frame into ``(X, y)``."""
    return df[FEATURE_COLUMNS].copy(), df[TARGET_COLUMN].astype(int).copy()


def basic_stats(df: pd.DataFrame) -> dict[str, object]:
    """Small summary used both by the EDA notebook and by unit tests."""
    return {
        "n_rows": int(len(df)),
        "n_features": int(len(FEATURE_COLUMNS)),
        "n_missing": int(df.isna().sum().sum()),
        "positive_rate": float(df[TARGET_COLUMN].mean()),
        "target_counts": df[TARGET_COLUMN].value_counts().to_dict(),
        "numeric_summary": df.describe().to_dict(),
    }


__all__ = [
    "load_raw",
    "clean",
    "load_clean",
    "features_and_target",
    "basic_stats",
    "CLEVELAND_RAW",
    "CLEVELAND_CLEAN",
]
