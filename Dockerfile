# Serving image for the Phase 10 final model (B_no_gender, 349 features).
#
# Multi-stage: wheels are built in a stage carrying a compiler, and only the
# installed environment is copied into the runtime stage. LightGBM and shap
# pull in build tooling that has no business in a production image.

# ---------------------------------------------------------------------------
# Stage 1 - build dependencies
# ---------------------------------------------------------------------------
FROM python:3.13-slim AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# libgomp1 is LightGBM's OpenMP runtime; build-essential is needed only here.
RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /build
COPY requirements-api.txt .
RUN python -m venv /opt/venv \
    && /opt/venv/bin/pip install --upgrade pip \
    && /opt/venv/bin/pip install -r requirements-api.txt

# ---------------------------------------------------------------------------
# Stage 2 - runtime
# ---------------------------------------------------------------------------
FROM python:3.13-slim AS runtime

LABEL org.opencontainers.image.title="credit-default-risk-scoring" \
      org.opencontainers.image.description="Calibrated PD and cost-sensitive lending decision. RESEARCH DEMONSTRATION ONLY - not for real lending decisions." \
      org.opencontainers.image.licenses="MIT"

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PATH="/opt/venv/bin:$PATH"

# libgomp1 must remain at runtime: LightGBM links against it.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /opt/venv /opt/venv

# Non-root. The scoring service needs no write access to anything in the image.
RUN useradd --create-home --shell /usr/sbin/nologin --uid 10001 appuser
WORKDIR /app

# Only what the request path touches. No notebooks, tests, training scripts,
# and above all no data.
COPY --chown=appuser:appuser src/ ./src/
COPY --chown=appuser:appuser api/ ./api/
COPY --chown=appuser:appuser configs/config.yaml ./configs/config.yaml
COPY --chown=appuser:appuser configs/economics.yaml ./configs/economics.yaml

# The frozen artifacts. Produced by the pipeline, not committed to git - see
# README "How to run". The build fails here if they are absent, which is the
# intended behaviour: an image without a verified model should not exist.
COPY --chown=appuser:appuser models/final_model.joblib ./models/
COPY --chown=appuser:appuser models/final_manifest.json ./models/
COPY --chown=appuser:appuser models/feature_schema.json ./models/

USER appuser
EXPOSE 8000

# Fails the container if the model did not load or its hash does not match the
# manifest, rather than serving 503s or - worse - a different model.
HEALTHCHECK --interval=30s --timeout=5s --start-period=25s --retries=3 \
    CMD curl -fsS http://localhost:8000/health | grep -q '"status":"ok"' || exit 1

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
