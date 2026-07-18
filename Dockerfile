# syntax=docker/dockerfile:1.7
# ---------- Stage 1: build wheels once, keep runtime image slim -----------
FROM python:3.12-slim AS builder

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /wheels
COPY requirements.txt .
# --trusted-host lets the build succeed on corporate networks that
# TLS-intercept pypi.org (Zscaler / Netskope). On GitHub-hosted runners
# there is no interception, so the flag is a harmless no-op.
RUN pip wheel --wheel-dir /wheels \
      --trusted-host pypi.org \
      --trusted-host files.pythonhosted.org \
      --trusted-host pypi.python.org \
      -r requirements.txt

# ---------- Stage 2: runtime -----------------------------------------------
FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    PROJECT_ROOT=/app \
    MLFLOW_TRACKING_URI=file:/app/mlruns

# Run as an unprivileged user – required by many k8s admission controllers.
RUN useradd --create-home --uid 10001 appuser

WORKDIR /app
COPY --from=builder /wheels /wheels
COPY requirements.txt .
RUN pip install --no-index --find-links=/wheels -r requirements.txt \
    && rm -rf /wheels

# Copy source last so that dependency layers stay cache-friendly.
COPY src ./src
COPY models ./models
COPY data/download.sh ./data/download.sh

RUN chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request,sys; \
        r=urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3); \
        sys.exit(0 if r.status==200 else 1)"

CMD ["uvicorn", "src.serve.api:app", "--host", "0.0.0.0", "--port", "8000"]
