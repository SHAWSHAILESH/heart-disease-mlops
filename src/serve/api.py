"""FastAPI service exposing the trained heart-disease model.

Endpoints
---------
GET  /health   – liveness + model-loaded probe (used by Kubernetes probes)
GET  /model    – metadata + training metrics for the served pipeline
POST /predict  – accepts one patient's features, returns prediction + confidence
GET  /metrics  – Prometheus metrics (exposed by prometheus-fastapi-instrumentator)

Design notes
------------
* The model is loaded **once at startup** into module-level state so every
  request re-uses the same object. This is important for both latency and
  memory footprint in the k8s pod.
* The serving layer never re-implements preprocessing; the joblib artefact
  contains the full sklearn ``Pipeline`` (preprocessor + estimator).
* All requests emit a structured log line with a per-request correlation ID
  so that ``kubectl logs`` output is greppable for support / debugging.
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from prometheus_client import Counter, Histogram
from prometheus_fastapi_instrumentator import Instrumentator

from src.config import (
    FEATURE_COLUMNS,
    MODEL_ARTIFACT_PATH,
    MODEL_META_PATH,
)
from src.serve.schemas import (
    HealthResponse,
    ModelInfoResponse,
    Patient,
    PredictionResponse,
)

log = logging.getLogger("api")

# ---------------------------------------------------------------------------
# Model-loading helpers
# ---------------------------------------------------------------------------
_state: dict[str, Any] = {"pipeline": None, "meta": {}}


def _load_model() -> None:
    """Populate the module-level ``_state`` with the fitted pipeline + meta."""
    if not MODEL_ARTIFACT_PATH.exists():
        raise FileNotFoundError(
            f"Model artefact not found at {MODEL_ARTIFACT_PATH}. "
            "Run `python -m src.train` first."
        )
    _state["pipeline"] = joblib.load(MODEL_ARTIFACT_PATH)
    if MODEL_META_PATH.exists():
        _state["meta"] = json.loads(Path(MODEL_META_PATH).read_text())
    else:
        _state["meta"] = {}
    log.info("Loaded model %s (winner=%s)", MODEL_ARTIFACT_PATH.name, _state["meta"].get("winner"))


def _model_name() -> str:
    return _state["meta"].get("winner", "unknown")


def _model_version() -> str:
    return _state["meta"].get("trained_at_utc", "unknown")


# ---------------------------------------------------------------------------
# Custom Prometheus metrics (in addition to the HTTP defaults added by the
# instrumentator further down)
# ---------------------------------------------------------------------------
PRED_COUNTER = Counter(
    "hd_predictions_total",
    "Number of prediction requests served, labelled by predicted class.",
    labelnames=("label",),
)
PRED_LATENCY = Histogram(
    "hd_prediction_latency_seconds",
    "Latency of the /predict endpoint (excludes network / FastAPI overhead).",
    buckets=(0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0),
)


# ---------------------------------------------------------------------------
# App factory
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model once at process start, dispose at shutdown."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
    )
    try:
        _load_model()
    except FileNotFoundError as exc:
        # Do not crash the whole process – /health will report model_loaded=false
        # so k8s readiness probe fails cleanly.
        log.error("Startup: %s", exc)
    yield
    _state["pipeline"] = None


def create_app() -> FastAPI:
    app = FastAPI(
        title="Heart Disease Risk API",
        description=(
            "MLOps assignment – FastAPI service exposing a trained "
            "scikit-learn pipeline for the UCI Heart Disease Cleveland dataset."
        ),
        version="0.1.0",
        lifespan=lifespan,
    )

    # Prometheus middleware – exposes /metrics with standard HTTP metrics.
    Instrumentator().instrument(app).expose(app, endpoint="/metrics")

    @app.middleware("http")
    async def add_request_id(request: Request, call_next):
        """Attach a per-request UUID and log a structured line for every call."""
        req_id = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
        start = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        response.headers["x-request-id"] = req_id
        log.info(
            "req_id=%s method=%s path=%s status=%s elapsed_ms=%.2f",
            req_id, request.method, request.url.path,
            response.status_code, elapsed_ms,
        )
        return response

    # ------------------------------ endpoints -----------------------------
    @app.get("/health", response_model=HealthResponse, tags=["ops"])
    def health() -> HealthResponse:
        return HealthResponse(
            status="ok",
            model_loaded=_state["pipeline"] is not None,
        )

    @app.get("/model", response_model=ModelInfoResponse, tags=["ops"])
    def model_info() -> ModelInfoResponse:
        meta = _state["meta"]
        winner = meta.get("winner")
        winner_test_metrics: dict[str, float] | None = None
        if winner and "per_model" in meta:
            winner_test_metrics = meta["per_model"].get(winner, {}).get("test")
        return ModelInfoResponse(
            model_name=_model_name(),
            model_version=_model_version(),
            trained_at_utc=meta.get("trained_at_utc"),
            python_version=meta.get("python"),
            metrics=winner_test_metrics,
        )

    @app.post("/predict", response_model=PredictionResponse, tags=["inference"])
    def predict(patient: Patient) -> PredictionResponse:
        pipeline = _state["pipeline"]
        if pipeline is None:
            raise HTTPException(
                status_code=503,
                detail="Model not loaded – train the model and restart.",
            )

        row = pd.DataFrame([patient.model_dump()], columns=FEATURE_COLUMNS)
        with PRED_LATENCY.time():
            proba = float(pipeline.predict_proba(row)[0, 1])
        pred = int(proba >= 0.5)
        label = "disease" if pred == 1 else "no_disease"
        confidence = float(np.round(proba if pred == 1 else 1.0 - proba, 4))

        PRED_COUNTER.labels(label=label).inc()

        return PredictionResponse(
            prediction=pred,
            label=label,
            confidence=confidence,
            probability_disease=float(np.round(proba, 4)),
            model_name=_model_name(),
            model_version=_model_version(),
        )

    @app.exception_handler(Exception)
    async def unhandled(request: Request, exc: Exception):
        log.exception("Unhandled error on %s %s", request.method, request.url.path)
        return JSONResponse(
            status_code=500,
            content={"error": "internal_error", "detail": str(exc)},
        )

    return app


app = create_app()
