# ══════════════════════════════════════════════════════════════
#  Stage 1 — builder  (build tools stay here, never reach prod)
# ══════════════════════════════════════════════════════════════
FROM python:3.11-slim AS builder

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential gcc g++ libpq-dev \
    && rm -rf /var/lib/apt/lists/*

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

RUN pip install --upgrade pip --no-cache-dir

# ── Install CPU-only torch FIRST ──────────────────────────────────────────
# Must come before requirements.txt so sentence-transformers + deepeval
# don't pull the 2 GB GPU wheel as a transitive dependency.
RUN pip install --no-cache-dir \
    "torch==2.3.1+cpu" \
    --extra-index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ── Strip ~400 MB of unnecessary files from the venv ─────────────────────
# torch ships its full test suite + benchmark tools inside site-packages.
RUN find /opt/venv -type d -name "__pycache__"          -exec rm -rf {} + 2>/dev/null; \
    find /opt/venv -name "*.pyc" -o -name "*.pyo"       -delete          2>/dev/null; \
    find /opt/venv -name "*.dist-info"                  -exec rm -rf {} + 2>/dev/null; \
    find /opt/venv -name "*.egg-info"                   -exec rm -rf {} + 2>/dev/null; \
    find /opt/venv -type d -name "tests"                -exec rm -rf {} + 2>/dev/null; \
    find /opt/venv -type d -name "test"                 -exec rm -rf {} + 2>/dev/null; \
    find /opt/venv -path "*/torch/test*"                -exec rm -rf {} + 2>/dev/null; \
    find /opt/venv -path "*/torch/utils/benchmark*"     -exec rm -rf {} + 2>/dev/null; \
    find /opt/venv -path "*/caffe2/python/test*"        -exec rm -rf {} + 2>/dev/null; \
    find /opt/venv -name "*.so" -exec strip --strip-debug {} + 2>/dev/null; \
    true

# ══════════════════════════════════════════════════════════════
#  Stage 2 — runtime  (lean, no compiler toolchain)
# ══════════════════════════════════════════════════════════════
FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
        libpq5 curl \
    && rm -rf /var/lib/apt/lists/*

# Copy only the stripped venv from builder
COPY --from=builder /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

WORKDIR /app

# .dockerignore excludes venv/, .git/, logs/, *.faiss, *.db, model cache
COPY . .

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    DEEPEVAL_TELEMETRY_OPT_OUT=YES \
    HF_HOME=/hf_cache \
    TRANSFORMERS_CACHE=/hf_cache

# Both ports declared — compose picks the right CMD per service
EXPOSE 8000 8501

# Default: API. Override in docker-compose for the UI service.
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
