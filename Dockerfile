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
    && /opt/venv/bin/pip uninstall -y opencv-python torch torchvision ultralytics || true \
    && /opt/venv/bin/pip install --no-cache-dir --force-reinstall --no-deps opencv-python-headless

FROM python:3.12-slim-bookworm

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PATH="/opt/venv/bin:$PATH" \
    PYTHONPATH=/app \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    ORT_NUM_THREADS=1 

COPY --from=builder /opt/venv /opt/venv

RUN groupadd --system --gid 101 appgroup \
    && useradd --system --uid 101 --gid appgroup --no-create-home appuser 

ARG MODEL_DOWNLOAD_URL=https://github.com/CodeEmmanuel-beep/SignalVision/releases/download/model-v1.0.0/best.onnx

RUN apt-get update && apt-get install -y --no-install-recommends curl ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /app/models \
    && curl -fsSL -o /app/models/best.onnx "${MODEL_DOWNLOAD_URL}" \
    && test -s /app/models/best.onnx \
    && mkdir -p /app/logs \
    && chown -R appuser:appgroup /app/models /app/logs


COPY --chown=appuser:appgroup . /app

USER appuser

EXPOSE 8000

CMD ["sh", "-c","uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]