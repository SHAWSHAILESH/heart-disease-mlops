# MLOps Assignment 01 — Heart Disease Risk Prediction

**Course:** AIMLCZG523 – Machine Learning Operations
**Dataset:** UCI Heart Disease (Cleveland) — 303 patients × 13 clinical features + binary target
**Repository:** https://github.com/SHAWSHAILESH/heart-disease-mlops
**Walk-through video:** [`docs/walkthrough.mp4`](walkthrough.mp4) — 17 scenes, ~1:47, hard-burned subtitles + a side-car [`walkthrough.srt`](walkthrough.srt) captions file (no voice-over, as required).

---

## 1. Project overview

The goal is to build a **production-shaped** ML system, not just a notebook:
data acquisition, cleaning, feature engineering, two competing models with
principled selection, experiment tracking, a serialised inference pipeline,
a FastAPI service, a Docker image, a Kubernetes deployment, an automated CI
pipeline, and Prometheus + Grafana monitoring. Every step in this report is
reproducible from `README.md`.

![Architecture](architecture.png)

A single scikit-learn `Pipeline` object (`preprocessor + estimator`) is the
"contract" between training and serving: the same joblib artefact that
`src.train` produces is what the FastAPI process loads at startup, which
eliminates the classic train/serve skew problem.

---

## 2. Setup / install

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
bash data/download.sh          # fetches processed.cleveland.data + docs
python -m src.train            # trains + logs + persists winning model
uvicorn src.serve.api:app --host 0.0.0.0 --port 8088   # optional
```

Docker + Kubernetes commands are in `README.md`.

---

## 3. Data acquisition & EDA

The download script pulls the four regional UCI files (Cleveland, Hungarian,
Switzerland, Long-Beach VA) plus the `heart-disease.names` documentation.
Training targets the **Cleveland** subset (14 columns, 303 rows) because it
is the only one with all fields populated at usable rates.

Cleaning steps (`src/data.py:clean`):

1. Coerce every column to numeric (`?` → `NaN`).
2. Impute the two features that actually have missing values — `ca` (n=4)
   and `thal` (n=2) — with the column median (robust to the handful of
   extreme values in the small sample).
3. Binarise the target: severity ≥ 1 → 1 (disease), 0 otherwise.
4. Cast the ordinal/categorical columns to `int` for stable one-hot naming.

**Key EDA findings** (see `notebooks/01_eda.ipynb`):

| Question | Finding |
|---|---|
| Class balance | 54% no-disease / 46% disease → mild imbalance, no resampling needed |
| Missingness | Only `ca` (~1.3%) and `thal` (~0.7%) — median imputation is sufficient |
| Scale | `chol` ranges to 600, `oldpeak` in single digits → scaling is essential |
| Strongest positive correlations with target | `cp`, `exang`, `oldpeak`, `ca`, `thal` |
| Strongest negative correlation | `thalach` (fitter patients ⇒ less disease) |

The takeaways drive the pipeline in section 4: `StandardScaler` for
numerics, `OneHotEncoder(handle_unknown='ignore')` for categoricals, stratified
splits to preserve the class ratio, and two model families (linear + tree
ensemble) that make different assumptions about the signal.

---

## 4. Feature engineering & model development

Preprocessing (`src/preprocess.py`) is a single `ColumnTransformer`:

```python
numeric_pipeline = Pipeline([
    ("impute", SimpleImputer(strategy="median")),
    ("scale",  StandardScaler()),
])
categorical_pipeline = Pipeline([
    ("impute", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
])
```

Two candidate model families are searched via `GridSearchCV` (5-fold
`StratifiedKFold`, refit on `roc_auc`):

| Family              | Search grid                                                     |
|---------------------|-----------------------------------------------------------------|
| Logistic Regression | `C ∈ {0.1, 1.0, 3.0}`, `penalty ∈ {l1, l2}`, `solver=liblinear` |
| Random Forest       | `n_estimators ∈ {200, 400}`, `max_depth ∈ {None, 6}`, `min_samples_split ∈ {2, 5}` |

Each winning combination is re-scored with a fresh 5-fold `cross_validate`
using accuracy, precision, recall, F1 and ROC-AUC, then evaluated once on
the held-out 20% test set.

### Model comparison (actual output)

| Model               | CV ROC-AUC | Test ROC-AUC | Test acc. | Test precision | Test recall | Test F1 |
|---------------------|-----------:|-------------:|----------:|---------------:|------------:|--------:|
| Logistic Regression |  **0.907** |    **0.959** |     0.869 |          0.833 |       0.893 |   0.862 |
| Random Forest       |      0.900 |        0.947 |     0.885 |          0.839 |       0.929 |   0.881 |

Winner is chosen by mean CV ROC-AUC (more stable than a single-split test
score): **Logistic Regression with `C=1.0`, `penalty=l1`**.

The Random Forest actually edges out on test-set accuracy, F1 and recall,
but its CV ROC-AUC is lower and noisier (`std=0.030` vs `0.011` for LR),
so LR is the safer production pick. This is also the smaller and faster
model — meaningful in a k8s pod that scales horizontally.

### Confusion matrix + ROC (winner)

Both charts are logged as MLflow artefacts and also mirrored to
`models/plots/` for inclusion in this report:

- `models/plots/cm_logistic_regression.png`
- `models/plots/roc_logistic_regression.png`

---

## 5. Experiment tracking (MLflow)

Backend: **SQLite** at `mlflow.db`, artefacts on local disk under `mlruns/`.
Configured via `src/config.py` (`MLFLOW_TRACKING_URI` env var can override).

Per training run the pipeline logs:

- Params: full grid, best hyperparameters, model family, Python version, dataset tag
- Metrics: `cv_{metric}_mean/std` for accuracy, precision, recall, F1, ROC-AUC + all test-set metrics
- Artefacts: `plots/cm_<model>.png`, `plots/roc_<model>.png`, and the full sklearn model (`mlflow.sklearn.log_model`)

Open the UI with:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

Screenshot to include: `screenshots/mlflow_experiments.png`,
`screenshots/mlflow_run_detail.png`.

---

## 6. Model packaging & reproducibility

- `requirements.txt` pins every dependency (numpy, pandas, sklearn, mlflow,
  fastapi, ...). Wheels install cleanly under Python 3.12 on macOS Intel /
  Linux amd64.
- The winning pipeline is serialised with `joblib.dump` to
  `models/heart_disease_pipeline.joblib` and paired with a JSON metadata
  sidecar (`heart_disease_pipeline.meta.json`) that records the winner name,
  training timestamp, Python version and full metric bundle.
- The FastAPI service loads that joblib once at startup — no preprocessing
  logic is re-implemented on the serving side. Same pipeline in train and
  serve ⇒ zero skew.

---

## 7. CI/CD pipeline

`.github/workflows/ci.yml`:

```
Trigger:  push · pull_request · workflow_dispatch on main
Job 1 (test):
  ├── actions/setup-python@v5  (Python 3.12, pip cache)
  ├── pip install -r requirements.txt
  ├── bash data/download.sh
  ├── ruff check src tests
  ├── pytest --cov=src --cov-report=xml
  ├── python -m src.train
  └── upload-artifact: models/*, plots/*, coverage.xml
Job 2 (docker, needs: test):
  ├── retrain (image needs the artefact)
  ├── docker/build-push-action@v6 with GHA cache
  └── kubeconform static-validation of deploy/k8s/*
```

The pipeline fails fast on any lint error, test failure or training error.
Coverage and model artefacts are uploaded every run.

Screenshots to include: `screenshots/gha_run.png`, `screenshots/gha_job_details.png`.

---

## 8. Containerisation

The Dockerfile is a two-stage build on `python:3.12-slim`:

1. **builder** – `pip wheel -r requirements.txt` into `/wheels`
2. **runtime** – installs from local wheels, copies `src/`, `models/` and
   the download script, runs as an unprivileged `appuser` (UID 10001), and
   exposes port 8000 with a `HEALTHCHECK` that hits `/health`.

Local build:

```bash
docker build -t heart-disease-api:local .
docker run --rm -p 8088:8000 heart-disease-api:local
```

Result: 1.4 GB image (dominated by numpy/scipy/sklearn/mlflow wheels).

The `docker-compose.yml` brings up the API together with **Prometheus** (on
:9090) and **Grafana** (on :3000, anonymous viewer enabled, provisioned
dashboard).

Screenshots to include: `screenshots/docker_build.png`, `screenshots/curl_predict.png`.

---

## 9. Production deployment (local Kubernetes on Rancher Desktop / k3s)

`deploy/k8s/`:

- `namespace.yaml` – dedicated `heart-disease` namespace
- `deployment.yaml` – 2 replicas, rolling update, liveness + readiness on
  `/health`, resource requests/limits, security context (`runAsNonRoot`,
  drop-all capabilities)
- `service.yaml` – ClusterIP (in-cluster scraping)
- `service-lb.yaml` – Klipper LoadBalancer bound to `127.0.0.1:8080`
- `ingress.yaml` – Traefik ingress on `heart-disease.localhost`
- `kustomization.yaml` – applies all of the above via `kubectl apply -k`

Apply and verify:

```bash
kubectl apply -k deploy/k8s
kubectl -n heart-disease get pods,svc,ingress
curl -X POST http://127.0.0.1:8080/predict -H 'content-type: application/json' \
     -d @docs/sample_request.json
```

Actual output during development:

```
{"prediction":0,"label":"no_disease","confidence":0.8474,
 "probability_disease":0.1526,"model_name":"logistic_regression", ...}
```

Screenshots to include: `screenshots/kubectl_get_pods.png`,
`screenshots/kubectl_logs.png`, `screenshots/curl_via_lb.png`.

---

## 10. Monitoring & logging

**Logging** — every HTTP request is tagged with an `x-request-id` and
emitted as a structured line by the FastAPI middleware:

```
req_id=989a241d84fe method=POST path=/predict status=200 elapsed_ms=15.21
```

**Prometheus** — the API exposes `/metrics` via
`prometheus-fastapi-instrumentator`, plus two custom series:

- `hd_predictions_total{label="disease|no_disease"}` – business counter
- `hd_prediction_latency_seconds` – histogram of model-only latency

`deploy/monitoring/prometheus.yml` scrapes the API service. In Docker Compose,
Prometheus targets `api:8000`; in Kubernetes, the pod annotations
`prometheus.io/scrape: "true"` make it discoverable by a Prometheus operator
if one is installed.

**Grafana** — auto-provisioned via `deploy/monitoring/grafana/dashboards.yml`,
loading `heart-disease-api.json`:

- Total predictions, split by label
- p95 predict latency (ms)
- HTTP 5xx rate
- Time series: prediction throughput by label, latency percentiles,
  requests by status

Screenshots to include: `screenshots/prometheus_targets.png`,
`screenshots/grafana_dashboard.png`.

---

## 11. Testing

`tests/` runs in ~1.5 s and covers:

- `test_data.py` – raw shape, target binarisation, no NaN after cleaning
- `test_preprocess.py` – numeric scaling produces zero-mean columns,
  categorical one-hot expansion, safe handling of unseen categories
- `test_evaluate.py` – metric bundle keys/ranges, plotting helpers write
  non-empty PNGs
- `test_api.py` – `/health`, `/model`, `/predict` happy path, 422 on
  invalid + missing fields, Prometheus counter increments,
  `x-request-id` round-trip

15/15 passing.

---

## 12. Reproducibility statement

Every result in this report was produced by running the checked-in scripts
from a clean venv (`python3.12 -m venv .venv && pip install -r requirements.txt`)
after `bash data/download.sh`. No manual data manipulation, no hidden state.
The winning model's metrics come directly from
`models/heart_disease_pipeline.meta.json` produced by `python -m src.train`.

---

## 13. Deliverables checklist

| Deliverable | Location |
|---|---|
| GitHub repository | https://github.com/SHAWSHAILESH/heart-disease-mlops |
| Code + Dockerfile + requirements | `src/`, `Dockerfile`, `requirements.txt` |
| Dataset + download script | `data/raw/`, `data/download.sh` |
| Notebooks | `notebooks/01_eda.ipynb` |
| Scripts (train + inference) | `src/train.py`, `src/serve/api.py` |
| Unit tests | `tests/` (15 tests) |
| GitHub Actions workflow | `.github/workflows/ci.yml` |
| Kubernetes manifests | `deploy/k8s/` |
| Screenshots | `screenshots/` |
| Written report | `docs/report.md` (this file) |
| Deployed API access | local Rancher k3s, `http://127.0.0.1:8080/predict` |
| Video recording | `docs/walkthrough.mp4` (~1:47, 17 scenes) with side-car `docs/walkthrough.srt` captions and a `docs/walkthrough.webm` mirror |
| Written PDF report | `docs/report.pdf` (generated from this markdown via `tools/build_report_pdf.py`) |
