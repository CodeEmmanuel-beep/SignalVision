FROM python:3.12-slim-bookworm AS builder

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libssl-dev \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

RUN python -m venv /opt/venv

RUN /opt/venv/bin/pip install --upgrade pip \
    && /opt/venv/bin/pip install --no-cache-dir -r requirements.txt \
    && /opt/venv/bin/pip uninstall -y opencv-python || true \
    && /opt/venv/bin/pip install --no-cache-dir --force-reinstall --no-deps opencv-python-headless

FROM python:3.12-slim-bookworm

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PATH="/opt/venv/bin:$PATH" \
    PYTHONPATH=/app \
    YOLO_CONFIG_DIR=/tmp/Ultralytics \
    LOG_DIR=/app/logs \
    KAGGLEHUB_CACHE=/tmp/kagglehub

COPY --from=builder /opt/venv /opt/venv

RUN groupadd --system --gid 101 appgroup \
    && useradd --system --uid 101 --gid appgroup --no-create-home appuser \
    && mkdir -p /tmp/kagglehub /tmp/Ultralytics /app/logs \
    && chown -R appuser:appgroup /tmp/kagglehub /tmp/Ultralytics /app/logs

COPY --chown=appuser:appgroup . /app

USER appuser

EXPOSE 8000

CMD ["sh", "-c","uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]