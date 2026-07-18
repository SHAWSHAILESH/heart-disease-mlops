# Heart Disease Risk – End-to-End MLOps

A self-contained MLOps reference implementation that trains a classifier on
the UCI Heart Disease (Cleveland) dataset, tracks experiments with MLflow,
serves predictions via a FastAPI container, deploys to a local Kubernetes
cluster, and monitors traffic with Prometheus + Grafana.

Built as coursework for **AIMLCZG523 – Machine Learning Operations,
Assignment 01**.

![Architecture](docs/architecture.png)

---

## Repository layout

```
college-mlops-assignment/
├── data/
│   ├── download.sh                     # UCI download script
│   ├── raw/                            # populated by download.sh
│   └── processed/                      # cleaned CSV cache
├── notebooks/
│   └── 01_eda.ipynb                    # executed EDA
├── src/
│   ├── config.py                       # paths + hyperparameters
│   ├── data.py                         # load + clean
│   ├── preprocess.py                   # sklearn Pipeline + ColumnTransformer
│   ├── evaluate.py                     # metrics + plots
│   ├── train.py                        # GridSearchCV + MLflow logging
│   └── serve/
│       ├── api.py                      # FastAPI app
│       └── schemas.py                  # Pydantic models
├── tests/                              # pytest suite (data + preprocess + API)
├── models/                             # heart_disease_pipeline.joblib
├── deploy/
│   ├── k8s/                            # Deployment · Service · Ingress
│   └── monitoring/                     # Prometheus + Grafana
├── Dockerfile
├── docker-compose.yml                  # API + Prometheus + Grafana
├── .github/workflows/ci.yml            # lint · test · train · build
├── requirements.txt
├── docs/                               # architecture diagram + final report
└── screenshots/                        # populated during submission
```

---

## Quick start

```bash
# 1) Create an isolated Python environment
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2) Grab the dataset
bash data/download.sh

# 3) Train + log everything to MLflow (SQLite-backed local server)
python -m src.train

# 4) Inspect the MLflow UI
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
# → open http://127.0.0.1:5000

# 5) Run the API locally
uvicorn src.serve.api:app --host 0.0.0.0 --port 8088
# → open http://127.0.0.1:8088/docs   (Swagger UI)

# 6) Run the tests + lint
ruff check src tests
pytest -q
```

---

## Docker

```bash
docker build -t heart-disease-api:local .
docker run --rm -p 8088:8000 heart-disease-api:local
curl -s http://127.0.0.1:8088/health
```

Full monitoring stack (API + Prometheus + Grafana):

```bash
docker compose up --build
# api        → http://127.0.0.1:8088
# prometheus → http://127.0.0.1:9090
# grafana    → http://127.0.0.1:3000    (anonymous viewer enabled)
```

---

## Kubernetes (local Rancher Desktop / k3s)

```bash
# Build the image inside the Rancher-controlled Docker daemon so k3s can see it
docker build -t heart-disease-api:local .

# Apply all manifests
kubectl apply -k deploy/k8s

# Wait for both replicas to be Ready
kubectl -n heart-disease get pods -w

# Hit the LoadBalancer (Klipper LB binds to 127.0.0.1 on macOS)
curl http://127.0.0.1:8080/health
curl -X POST http://127.0.0.1:8080/predict \
  -H 'content-type: application/json' \
  -d @docs/sample_request.json

# Or via Traefik Ingress
curl -H 'host: heart-disease.localhost' http://127.0.0.1/health
```

Tear down:

```bash
kubectl delete -k deploy/k8s
```

---

## Sample request

```json
{
  "age": 63, "sex": 1, "cp": 3, "trestbps": 145, "chol": 233,
  "fbs": 1, "restecg": 2, "thalach": 150, "exang": 0,
  "oldpeak": 2.3, "slope": 3, "ca": 0, "thal": 6
}
```

Sample response:

```json
{
  "prediction": 0,
  "label": "no_disease",
  "confidence": 0.8474,
  "probability_disease": 0.1526,
  "model_name": "logistic_regression",
  "model_version": "2026-07-16T18:20:57Z"
}
```

---

## API endpoints

| Method | Path      | Purpose                                            |
|--------|-----------|----------------------------------------------------|
| GET    | `/health` | Liveness + `model_loaded` flag (Kubernetes probe)  |
| GET    | `/model`  | Winning model name, timestamp, held-out metrics    |
| POST   | `/predict`| Score one patient – JSON body → prediction + prob  |
| GET    | `/metrics`| Prometheus exposition (default HTTP + custom bits) |
| GET    | `/docs`   | Swagger UI                                         |

Custom Prometheus metrics: `hd_predictions_total{label}`, `hd_prediction_latency_seconds`.

---

## CI/CD

`.github/workflows/ci.yml` runs on every push and PR:

1. Install pinned dependencies (`requirements.txt`, pip cache keyed on the file)
2. Download the UCI dataset
3. `ruff check` (lint) and `pytest --cov` (unit tests + coverage)
4. `python -m src.train` – full training run with MLflow
5. Upload the trained artefacts and coverage.xml
6. Build the Docker image with buildx + GHA layer cache
7. `kubeconform` static-validation of the Kubernetes manifests

The pipeline fails on any lint, test, or training error.

---

## Report + submission

- Full write-up: [`docs/report.md`](docs/report.md) — EDA, model selection,
  MLflow summary, deployment walk-through, screenshots.
- Print-ready PDF: [`docs/report.pdf`](docs/report.pdf) — regenerate with
  `python tools/build_report_pdf.py` (pandoc → HTML → WeasyPrint).
- Walk-through video (no voice, subtitles required by the brief):
  [`docs/walkthrough.mp4`](docs/walkthrough.mp4) — 17 scenes / ~1:47.
  Captions are also shipped as a side-car SubRip file
  [`docs/walkthrough.srt`](docs/walkthrough.srt) so any player (VLC,
  QuickTime, browsers via `<track kind="subtitles">`) can toggle them.
  A VP9 copy is available at [`docs/walkthrough.webm`](docs/walkthrough.webm)
  for platforms that reject `.mp4`.

### Regenerate the video / PDF (docs-only tooling)

Optional dependencies live in `requirements-docs.txt` and are **not**
installed by CI or by the FastAPI runtime image.

```bash
brew install ffmpeg pango                         # one-time system deps
source .venv/bin/activate
pip install -r requirements-docs.txt

python tools/build_walkthrough_video.py           # docs/walkthrough.{mp4,srt,webm}
python tools/build_report_pdf.py                  # docs/report.pdf
python tools/build_submission_zip.py              # ~/heart-disease-mlops-submission.zip
```
