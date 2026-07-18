"""Tests for the metrics + plotting helpers."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.evaluate import (
    classification_metrics,
    plot_confusion_matrix,
    plot_roc_curve,
)


def test_metrics_bundle_returns_expected_keys() -> None:
    y_true = np.array([0, 1, 1, 0, 1, 0])
    y_pred = np.array([0, 1, 0, 0, 1, 1])
    y_proba = np.array([0.1, 0.9, 0.4, 0.2, 0.8, 0.6])

    metrics = classification_metrics(y_true, y_pred, y_proba)
    assert set(metrics.keys()) == {"accuracy", "precision", "recall", "f1", "roc_auc"}
    for value in metrics.values():
        assert 0.0 <= value <= 1.0


def test_plot_helpers_write_files(tmp_path: Path) -> None:
    y_true = np.array([0, 1, 1, 0, 1, 0])
    y_pred = np.array([0, 1, 0, 0, 1, 1])
    y_proba = np.array([0.1, 0.9, 0.4, 0.2, 0.8, 0.6])

    cm = plot_confusion_matrix(y_true, y_pred, title="cm", out_path=tmp_path / "cm.png")
    roc = plot_roc_curve(y_true, y_proba, title="roc", out_path=tmp_path / "roc.png")

    assert cm.exists() and cm.stat().st_size > 0
    assert roc.exists() and roc.stat().st_size > 0
