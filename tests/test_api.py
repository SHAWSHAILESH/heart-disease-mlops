"""Tests for the FastAPI service.

We inject the session-scoped ``fitted_pipeline`` fixture directly into the
module-level state so the API never has to look for a joblib file on disk.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from src.serve import api as api_module


@pytest.fixture(scope="module")
def client(fitted_pipeline):
    api_module._state["pipeline"] = fitted_pipeline
    api_module._state["meta"] = {
        "winner": "logistic_regression",
        "trained_at_utc": "2026-01-01T00:00:00Z",
        "python": "3.12.x",
        "per_model": {
            "logistic_regression": {"test": {"test_accuracy": 0.87, "test_roc_auc": 0.95}}
        },
    }
    with TestClient(api_module.app) as c:
        yield c


VALID_PAYLOAD = {
    "age": 63, "sex": 1, "cp": 3, "trestbps": 145, "chol": 233,
    "fbs": 1, "restecg": 2, "thalach": 150, "exang": 0,
    "oldpeak": 2.3, "slope": 3, "ca": 0, "thal": 6,
}


def test_health_reports_model_loaded(client) -> None:
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body == {"status": "ok", "model_loaded": True}


def test_model_info_returns_metadata(client) -> None:
    r = client.get("/model")
    assert r.status_code == 200
    body = r.json()
    assert body["model_name"] == "logistic_regression"
    assert "metrics" in body and "test_roc_auc" in body["metrics"]


def test_predict_happy_path(client) -> None:
    r = client.post("/predict", json=VALID_PAYLOAD)
    assert r.status_code == 200
    body = r.json()
    assert body["prediction"] in (0, 1)
    assert body["label"] in ("no_disease", "disease")
    assert 0.0 <= body["confidence"] <= 1.0
    assert 0.0 <= body["probability_disease"] <= 1.0
    assert body["model_name"] == "logistic_regression"


def test_predict_rejects_bad_input(client) -> None:
    bad = dict(VALID_PAYLOAD, age=-5)
    r = client.post("/predict", json=bad)
    assert r.status_code == 422


def test_predict_rejects_missing_field(client) -> None:
    bad = {k: v for k, v in VALID_PAYLOAD.items() if k != "age"}
    r = client.post("/predict", json=bad)
    assert r.status_code == 422


def test_metrics_endpoint_exposes_prometheus_data(client) -> None:
    client.post("/predict", json=VALID_PAYLOAD)
    r = client.get("/metrics")
    assert r.status_code == 200
    assert "hd_predictions_total" in r.text
    assert "hd_prediction_latency_seconds" in r.text


def test_request_id_header_is_returned(client) -> None:
    r = client.post("/predict", json=VALID_PAYLOAD, headers={"x-request-id": "abc123"})
    assert r.status_code == 200
    assert r.headers.get("x-request-id") == "abc123"
