"""End-to-end training script.

* Loads + cleans data
* Builds a preprocessing pipeline
* Trains two candidate models (Logistic Regression, Random Forest) with
  GridSearchCV over a small, well-motivated hyperparameter space
* Runs 5-fold cross-validation on the best estimator of each family
* Logs everything to MLflow (params, metrics, ROC curve, confusion matrix,
  serialised pipeline)
* Selects the winner by CV ROC-AUC and persists it to ``models/``

Invocation:
    python -m src.train                      # default settings
    python -m src.train --experiment demo    # custom MLflow experiment
"""

from __future__ import annotations

import argparse
import json
import logging
import platform
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import mlflow
import mlflow.sklearn  # noqa: E402  (side-effect import registers the flavour)
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline

from src.config import (
    CV_FOLDS,
    MLFLOW_EXPERIMENT_NAME,
    MLFLOW_TRACKING_URI,
    MODEL_ARTIFACT_PATH,
    MODEL_META_PATH,
    PROJECT_ROOT,
    RANDOM_SEED,
    TEST_SIZE,
)
from src.data import features_and_target, load_clean
from src.evaluate import (
    classification_metrics,
    cv_summary,
    plot_confusion_matrix,
    plot_roc_curve,
)
from src.preprocess import build_preprocessor

log = logging.getLogger("train")

SCORING = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc",
}


@dataclass
class Candidate:
    """A single model family we search over."""

    name: str
    estimator: Any
    param_grid: dict[str, list[Any]] = field(default_factory=dict)


def candidate_models() -> list[Candidate]:
    """Return the shortlist of estimators tuned via GridSearchCV.

    Grids are intentionally tiny so training finishes in seconds on CI.
    """
    return [
        Candidate(
            name="logistic_regression",
            estimator=LogisticRegression(
                solver="liblinear",
                max_iter=1000,
                random_state=RANDOM_SEED,
            ),
            param_grid={
                "model__C": [0.1, 1.0, 3.0],
                "model__penalty": ["l1", "l2"],
            },
        ),
        Candidate(
            name="random_forest",
            estimator=RandomForestClassifier(
                random_state=RANDOM_SEED,
                n_jobs=-1,
            ),
            param_grid={
                "model__n_estimators": [200, 400],
                "model__max_depth": [None, 6],
                "model__min_samples_split": [2, 5],
            },
        ),
    ]


def build_pipeline(estimator: Any) -> Pipeline:
    """Attach the preprocessing block in front of the classifier."""
    return Pipeline(
        steps=[
            ("preprocess", build_preprocessor()),
            ("model", estimator),
        ]
    )


def tune_and_evaluate(
    candidate: Candidate,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    plots_dir: Path,
) -> tuple[Pipeline, dict[str, Any]]:
    """Fit GridSearchCV for one candidate; log everything to the active MLflow run."""
    pipeline = build_pipeline(candidate.estimator)
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_SEED)

    search = GridSearchCV(
        estimator=pipeline,
        param_grid=candidate.param_grid,
        scoring=SCORING,
        refit="roc_auc",
        cv=cv,
        n_jobs=-1,
        return_train_score=False,
    )
    search.fit(X_train, y_train)
    best_estimator: Pipeline = search.best_estimator_

    cv_scores = cross_validate(
        estimator=best_estimator,
        X=X_train,
        y=y_train,
        scoring=SCORING,
        cv=cv,
        n_jobs=-1,
    )
    cv_metrics = cv_summary(cv_scores)

    y_pred = best_estimator.predict(X_test)
    y_proba = best_estimator.predict_proba(X_test)[:, 1]
    test_metrics = {f"test_{k}": v for k, v in
                    classification_metrics(y_test.values, y_pred, y_proba).items()}

    cm_path = plot_confusion_matrix(
        y_test.values, y_pred,
        title=f"Confusion matrix – {candidate.name}",
        out_path=plots_dir / f"cm_{candidate.name}.png",
    )
    roc_path = plot_roc_curve(
        y_test.values, y_proba,
        title=f"ROC – {candidate.name}",
        out_path=plots_dir / f"roc_{candidate.name}.png",
    )

    mlflow.log_params({f"grid.{k}": v for k, v in candidate.param_grid.items()})
    mlflow.log_params({f"best.{k}": v for k, v in search.best_params_.items()})
    mlflow.log_metrics(cv_metrics)
    mlflow.log_metrics(test_metrics)
    mlflow.log_artifact(str(cm_path), artifact_path="plots")
    mlflow.log_artifact(str(roc_path), artifact_path="plots")

    # Log the full sklearn pipeline (preprocessor + model) so it can be
    # served directly via `mlflow models serve` if we ever want to.
    input_example = X_train.head(3)
    mlflow.sklearn.log_model(
        sk_model=best_estimator,
        name="model",
        input_example=input_example,
    )

    metrics_snapshot = {
        "cv": cv_metrics,
        "test": test_metrics,
        "best_params": search.best_params_,
        "cv_best_score_roc_auc": float(search.best_score_),
    }
    return best_estimator, metrics_snapshot


def train(experiment_name: str | None = None) -> dict[str, Any]:
    """Run the full training pipeline and persist the winning model."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
    )

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(experiment_name or MLFLOW_EXPERIMENT_NAME)

    df = load_clean()
    X, y = features_and_target(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_SEED,
    )

    plots_dir = PROJECT_ROOT / "models" / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    per_model: dict[str, dict[str, Any]] = {}
    trained: dict[str, Pipeline] = {}

    for candidate in candidate_models():
        log.info("Training %s ...", candidate.name)
        with mlflow.start_run(run_name=candidate.name):
            mlflow.set_tag("model_family", candidate.name)
            mlflow.set_tag("dataset", "uci_heart_cleveland")
            mlflow.set_tag("python", platform.python_version())
            fitted, metrics = tune_and_evaluate(
                candidate, X_train, y_train, X_test, y_test, plots_dir,
            )
        per_model[candidate.name] = metrics
        trained[candidate.name] = fitted
        log.info(
            "  %s -> CV ROC-AUC=%.4f  test ROC-AUC=%.4f",
            candidate.name,
            metrics["cv"]["cv_roc_auc_mean"],
            metrics["test"]["test_roc_auc"],
        )

    winner_name = max(
        per_model.keys(), key=lambda n: per_model[n]["cv"]["cv_roc_auc_mean"]
    )
    winner = trained[winner_name]
    log.info("Winning model: %s", winner_name)

    # Persist the final artefact alongside a small metadata sidecar so the
    # FastAPI service can advertise which model it is currently serving.
    MODEL_ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(winner, MODEL_ARTIFACT_PATH)

    meta = {
        "winner": winner_name,
        "artifact": MODEL_ARTIFACT_PATH.name,
        "trained_at_utc": pd.Timestamp.utcnow().isoformat(),
        "python": platform.python_version(),
        "per_model": per_model,
    }
    MODEL_META_PATH.write_text(json.dumps(meta, indent=2, default=str))
    log.info("Saved model to %s", MODEL_ARTIFACT_PATH)

    # Emit final summary as JSON for CI logs / debugging.
    print(json.dumps(meta, indent=2, default=str))
    return meta


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train heart-disease classifiers")
    parser.add_argument(
        "--experiment", default=MLFLOW_EXPERIMENT_NAME,
        help="MLflow experiment name (default: %(default)s)",
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = parse_args(sys.argv[1:])
    train(experiment_name=args.experiment)
