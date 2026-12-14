# ============================================================================
# GraphGuard AI - CPU-only demo image
#
# Deliberately lean: no CUDA wheels, no Jupyter, no dev tools. The raw dataset
# (~700 MB) is never copied into the image - it is mounted at runtime.
# Build:  docker compose up -d --build      (or: docker build -t graphguard .)
# ============================================================================

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

WORKDIR /app

# 1) dependencies first (layer caching) - CPU torch wheels only
COPY requirements.txt .
RUN pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt

# 2) application code + precomputed artefacts (metrics/figures/reports are
#    committed; data/processed is mounted at runtime by docker-compose)
COPY .streamlit/ .streamlit/
COPY src/ ./src/
COPY app/ ./app/
COPY tests/ ./tests/
COPY outputs/metrics/ ./outputs/metrics/
COPY outputs/figures/ ./outputs/figures/
COPY outputs/reports/ ./outputs/reports/

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')"

CMD ["streamlit", "run", "app/app.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true"]
