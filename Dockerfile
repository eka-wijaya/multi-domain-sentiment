# Dockerfile
FROM python:3.11-slim

# --- System deps (lightweight) ---
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential curl && \
    rm -rf /var/lib/apt/lists/*

# --- Runtime env ---
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TOKENIZERS_PARALLELISM=false \
    MAX_BATCH=64 \
    MODEL_PATH=/app/artifacts/model

WORKDIR /app

# --- Install deps first (layer cache friendly) ---
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# --- App code & artifacts (model will be volume-mounted too) ---
COPY src ./src
COPY artifacts ./artifacts

EXPOSE 8000

# uvicorn directly (lean). For heavier loads, swap to gunicorn+uvicorn workers.
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]