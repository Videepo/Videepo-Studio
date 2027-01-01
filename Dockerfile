# syntax=docker/dockerfile:1.7
# Stage 1: Build React/Vite Directorial Workbench SPA
FROM node:22-alpine AS frontend-build
WORKDIR /build/frontend
COPY frontend/package.json frontend/package-lock.json* ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

# Stage 2: Hardened non-root Python 3.12 + FFmpeg control-plane runtime (PodSecurity: restricted)
FROM python:3.12-slim AS runtime
ARG INSTALL_PYIQA=0

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOME=/tmp/videepo \
    VIDEEPO_DATA_ROOT=/data/videepo \
    VIDEEPO_MODELS_DIR=/data/videepo/models \
    VIDEEPO_HOST=0.0.0.0 \
    VIDEEPO_PORT=8788

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 65532 nonroot \
    && useradd --uid 65532 --gid 65532 --create-home --home-dir /tmp/videepo --shell /usr/sbin/nologin nonroot \
    && mkdir -p /app/backend /app/frontend/dist /data/videepo /tmp/videepo \
    && chown -R 65532:65532 /app /data/videepo /tmp/videepo

WORKDIR /app/backend
COPY backend/requirements-k3s.txt /app/backend/requirements-k3s.txt
RUN pip install --no-cache-dir -r /app/backend/requirements-k3s.txt \
    && if [ "$INSTALL_PYIQA" = "1" ]; then pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu torch torchvision pyiqa; fi

# Ensure headless cv2 wins if a transitive dependency (e.g. scenedetect) pulled GUI opencv-python
RUN pip uninstall -y opencv-python opencv-python-headless >/dev/null 2>&1 || true \
    && pip install --no-cache-dir --no-deps "opencv-python-headless>=4.10.0"

COPY --chown=65532:65532 backend/app /app/backend/app
COPY --chown=65532:65532 backend/gpu_agent.py /app/backend/gpu_agent.py
COPY --chown=65532:65532 scripts/migrate_sqlite_to_postgres.py /app/scripts/migrate_sqlite_to_postgres.py
COPY --from=frontend-build --chown=65532:65532 /build/frontend/dist /app/frontend/dist

USER 65532:65532
EXPOSE 8788

CMD ["sh", "-c", "exec uvicorn app.main:app --host \"${VIDEEPO_HOST:-0.0.0.0}\" --port \"${VIDEEPO_PORT:-8788}\" --proxy-headers --forwarded-allow-ips \"${VIDEEPO_FORWARDED_ALLOW_IPS:-127.0.0.1}\""]
