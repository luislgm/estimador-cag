# --- Etapa 1: instalar dependencias con uv ---
FROM python:3.11-slim AS builder

COPY --from=ghcr.io/astral-sh/uv:0.12.23 /uv /bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never

WORKDIR /app

# Primero solo los archivos de dependencias, para aprovechar la caché de capas
COPY pyproject.toml uv.lock ./
# Wheel del modelo de spaCy (dependencia local, ver pyproject.toml)
COPY vendor ./vendor
# Cross-encoder reranking (session 10) is optional: CPU torch adds several hundred MB.
# docker-compose builds with it; the published image (CI) does not
ARG INSTALL_RERANK=false
RUN --mount=type=cache,target=/root/.cache/uv \
    if [ "$INSTALL_RERANK" = "true" ]; then extra="--extra rerank"; else extra=""; fi && \
    uv sync --locked --no-dev --no-install-project $extra

# --- Etapa 2: imagen final, sin uv ni herramientas de build ---
FROM python:3.11-slim

RUN useradd --create-home --uid 1000 appuser \
    # Owned by appuser so the hf_cache volume (reranking model) is writable
    && mkdir -p /home/appuser/.cache/huggingface \
    && chown -R appuser:appuser /home/appuser/.cache

WORKDIR /app

COPY --from=builder /app/.venv /app/.venv
COPY app ./app
# Migraciones de la base de datos de la ingesta y datos de origen (catálogo y ejemplos)
COPY alembic.ini ./
COPY alembic ./alembic
COPY --chown=appuser:appuser data ./data
# Scripts de línea de comandos (p. ej. scripts/compare.py)
COPY scripts ./scripts

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    APP_ENV=production \
    LOG_LEVEL=INFO

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"

# Con base de datos configurada, aplica las migraciones antes de arrancar
CMD ["sh", "-c", "if [ -n \"$DATABASE_URL\" ]; then alembic upgrade head; fi && exec uvicorn app.main:app --host 0.0.0.0 --port 8000"]
