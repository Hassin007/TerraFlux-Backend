# ==============================================================================
# TerraFlux Production Backend Dockerfile
# Optimized for Python 3.12, Geospatial C-Libraries, and Gunicorn/Uvicorn
# ==============================================================================

FROM python:3.12-slim-bookworm AS runtime

# Set environment defaults
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PORT=8000 \
    WORKERS=1 \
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
COPY requirements.txt .
RUN pip install --no-cache-dir -U pip setuptools wheel && \
    pip install --no-cache-dir -r requirements.txt

# Copy application source code
COPY backend/ ./backend/

# Create runtime cache/output directories and set permissions
RUN mkdir -p data/cache data/agent_generated /tmp/matplotlib && \
    chown -R appuser:appuser /app /tmp/matplotlib

USER appuser

EXPOSE 8000

# Docker Healthcheck
HEALTHCHECK --interval=30s --timeout=10s --start-period=15s --retries=3 \
    CMD curl -f http://localhost:${PORT}/health || exit 1

# Production ASGI server with Gunicorn process manager and Uvicorn workers
CMD exec gunicorn backend.main:app \
    -w ${WORKERS:-1} \
    -k uvicorn.workers.UvicornWorker \
    --bind 0.0.0.0:${PORT:-8000} \
    --timeout 120 \
    --access-logfile - \
    --error-logfile -

