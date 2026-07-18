"""Tests for the preprocessing pipeline."""

from __future__ import annotations

import numpy as np

from src.config import CATEGORICAL_FEATURES, NUMERIC_FEATURES
from src.data import features_and_target, load_clean
from src.preprocess import build_preprocessor


def test_preprocessor_expands_categoricals_and_scales_numerics() -> None:
    df = load_clean()
    X, _ = features_and_target(df)
    pre = build_preprocessor().fit(X)

    transformed = pre.transform(X)
    n_num = len(NUMERIC_FEATURES)
    # Sanity: numeric columns are scaled to roughly zero mean.
    numeric_slice = transformed[:, :n_num]
    assert np.allclose(numeric_slice.mean(axis=0), 0, atol=1e-6)
    assert np.allclose(numeric_slice.std(axis=0), 1, atol=1e-1)

    # We must have MORE columns than input because categoricals get OHE-expanded.
    assert transformed.shape[1] > len(NUMERIC_FEATURES) + len(CATEGORICAL_FEATURES)


def test_preprocessor_handles_unknown_categories() -> None:
    df = load_clean()
    X, _ = features_and_target(df)
    pre = build_preprocessor().fit(X)

    novel = X.iloc[[0]].copy()
    novel.loc[:, "thal"] = 99  # a value that never appeared in training
    out = pre.transform(novel)
    assert out.shape[0] == 1
    assert np.isfinite(out).all()
