# ==============================================================================
# TerraFlux Production Backend Dockerfile
# Optimized for Python 3.12, Geospatial C-Libraries, and Gunicorn/Uvicorn
# ==============================================================================

FROM ghcr.io/astral-sh/uv:0.12.3@sha256:2d890623d310b57771ce840f0da5eed5fc6d657da05ffaa45d82797b53fa3abc AS uv
FROM python:3.12.10-slim-bookworm@sha256:fd95fa221297a88e1cf49c55ec1828edd7c5a428187e67b5d1805692d11588db AS runtime

# Set environment defaults
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PORT=8000 \
    WORKERS=1 \
    UV_PYTHON_DOWNLOADS=never \
    PATH="/app/.venv/bin:$PATH" \
    MPLCONFIGDIR=/tmp/matplotlib


WORKDIR /app

# Install Debian system dependencies required for Cartopy, GEOS, PROJ, GDAL, and Matplotlib fonts
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgeos-dev \
    libproj-dev \
    proj-data \
    libgdal-dev \
    gdal-bin \
    pkg-config \
    fontconfig \
    fonts-dejavu \
    curl \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Create non-root system user for security
RUN useradd -m -u 1001 -s /bin/bash appuser

# Install Python dependencies
COPY --from=uv /uv /usr/local/bin/uv
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-cache --python /usr/local/bin/python3.12

# Copy application source code
COPY backend/ ./backend/

# Create runtime cache/output directories and set permissions
RUN mkdir -p data/cache data/agent_generated /tmp/matplotlib && \
    chown appuser:appuser /app && \
    chown -R appuser:appuser /app/backend /app/data /tmp/matplotlib

USER appuser

EXPOSE 8000

# Docker Healthcheck
HEALTHCHECK --interval=30s --timeout=10s --start-period=15s --retries=3 \
    CMD curl -f http://localhost:${PORT}/ready || exit 1

# Production ASGI server with Gunicorn process manager and Uvicorn workers
CMD exec gunicorn backend.main:app \
    -w ${WORKERS:-1} \
    -k uvicorn.workers.UvicornWorker \
    --bind 0.0.0.0:${PORT:-8000} \
    --timeout 120 \
    --access-logfile - \
    --error-logfile -

