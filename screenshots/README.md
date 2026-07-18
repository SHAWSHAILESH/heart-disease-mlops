# Screenshot checklist

Capture each of the following and drop the file into this folder with the
exact filename listed. `docs/report.md` already references them.

Run everything from your `.venv`, and use **Cmd-Shift-4** on macOS (or
Cmd-Shift-5 for a window capture) to grab clean screenshots.

## 1. MLflow

Start the UI:
```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
open http://127.0.0.1:5000
```

- [ ] `mlflow_experiments.png`  — the experiments landing page showing both runs
- [ ] `mlflow_run_detail.png`   — click the logistic_regression run, screenshot the Metrics + Artefacts panels

## 2. FastAPI + curl

- [ ] `curl_predict.png`        — terminal showing `curl -X POST .../predict` returning JSON
- [ ] `swagger_docs.png`        — open `http://127.0.0.1:8088/docs`, expand `/predict`, hit "Try it out"

## 3. Docker

Build + run:
```bash
docker build -t heart-disease-api:local .
docker run --rm -p 8088:8000 heart-disease-api:local
```

- [ ] `docker_build.png`        — terminal showing "writing image ... naming to heart-disease-api:local"
- [ ] `docker_run_healthy.png`  — `docker ps` output showing status=(healthy) after ~30s

## 4. Kubernetes

```bash
kubectl apply -k deploy/k8s
kubectl -n heart-disease get pods,svc,ingress
kubectl -n heart-disease logs -l app=heart-disease-api --tail=20
curl http://127.0.0.1:8080/health
```

- [ ] `kubectl_get_pods.png`    — both pods `1/1 Running`
- [ ] `kubectl_logs.png`        — recent structured log lines
- [ ] `curl_via_lb.png`         — successful POST via LoadBalancer 8080

## 5. Prometheus + Grafana

```bash
docker compose up -d --build
open http://127.0.0.1:9090
open http://127.0.0.1:3000        # login admin / admin
```

- [ ] `prometheus_targets.png`  — Status → Targets, `heart-disease-api` UP
- [ ] `grafana_dashboard.png`   — dashboards → Heart-Disease → Heart Disease API. Fire a few requests first so panels have data.

## 6. GitHub Actions

After pushing to your personal repo:

- [ ] `gha_run.png`             — Actions tab, latest run all green
- [ ] `gha_job_details.png`     — click into "test" job, expand `pytest` step

That's every image cited in `docs/report.md`. Once collected, run the video
walkthrough (see `docs/video_script.md`).
