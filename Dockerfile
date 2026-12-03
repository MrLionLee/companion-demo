FROM node:22-slim AS frontend-builder
WORKDIR /build
RUN corepack enable
COPY package.json pnpm-lock.yaml tsconfig.json ./
RUN pnpm install --frozen-lockfile
COPY web ./web
COPY admin ./admin
RUN pnpm run build

FROM python:3.12-slim AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    LITELLM_LOCAL_MODEL_COST_MAP=True \
    COMPANION_APP_ROOT=/app \
    COMPANION_DATA_DIR=/app/.data \
    HOST=0.0.0.0 \
    PORT=8202

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
COPY assets ./assets
COPY scripts ./scripts
RUN pip install --no-cache-dir .
COPY --from=frontend-builder /build/dist ./dist
RUN mkdir -p /app/.data && chmod 700 /app/.data

EXPOSE 5202 5203 8202
CMD ["python", "scripts/docker_serve.py"]
