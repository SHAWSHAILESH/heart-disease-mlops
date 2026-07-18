# Video walkthrough script (~5 minutes)

Record with **QuickTime → File → New Screen Recording** (macOS built-in),
or [OBS](https://obsproject.com/) if you want a webcam overlay. Keep it
under 6 minutes; the assignment says "short".

Have two Terminal windows and one browser window open before starting so
you don't waste time launching things.

---

## Segment 1 — Repo tour (30 s)

- Show the project tree in your editor (`tree -L 2 -I '.venv|.git|mlruns'`).
- Mention: "single sklearn pipeline shared between training and serving".

## Segment 2 — Fresh training run (60 s)

```bash
cd ~/college-mlops-assignment
source .venv/bin/activate
python -m src.train | tail -20
```

Talk over it: "grid-search over Logistic Regression and Random Forest,
5-fold stratified CV, refit on ROC-AUC, everything logged to MLflow".

## Segment 3 — MLflow UI (45 s)

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

Open `http://127.0.0.1:5000`, click into both runs, show the metrics chart
comparing them, open the "Artifacts" tab and highlight the confusion matrix
+ ROC plots.

## Segment 4 — Tests + lint (30 s)

```bash
ruff check src tests
pytest -q
```

Highlight "15 passed".

## Segment 5 — Docker (30 s)

```bash
docker build -t heart-disease-api:local .   # or show completed build
docker run --rm -d -p 8088:8000 --name hd heart-disease-api:local
curl -s http://127.0.0.1:8088/health
curl -s -X POST http://127.0.0.1:8088/predict \
  -H 'content-type: application/json' -d @docs/sample_request.json
docker rm -f hd
```

## Segment 6 — Kubernetes (60 s)

```bash
kubectl apply -k deploy/k8s
kubectl -n heart-disease get pods,svc,ingress
curl http://127.0.0.1:8080/health
curl -X POST http://127.0.0.1:8080/predict \
  -H 'content-type: application/json' -d @docs/sample_request.json
kubectl -n heart-disease logs -l app=heart-disease-api --tail=10
```

## Segment 7 — Monitoring (45 s)

```bash
docker compose up -d prometheus grafana
open http://127.0.0.1:9090      # Status → Targets, show heart-disease-api UP
open http://127.0.0.1:3000      # Dashboards → Heart-Disease
```

Fire ~20 requests before opening the dashboard so panels have data:

```bash
for i in $(seq 1 20); do
  curl -s -X POST http://127.0.0.1:8080/predict \
    -H 'content-type: application/json' -d @docs/sample_request.json > /dev/null
done
```

## Segment 8 — CI (20 s)

Open the GitHub Actions tab of your personal repository, click the latest
green run, expand the "Run pytest with coverage" step.

## Segment 9 — Cleanup (10 s)

```bash
kubectl delete -k deploy/k8s
docker compose down
```

Sign off: "everything reproducible from `README.md`, thanks."
