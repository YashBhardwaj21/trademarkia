FROM python:3.11-slim

LABEL maintainer="semantic-search" \
      description="20 Newsgroups Semantic Search — FastAPI service"

WORKDIR /app

# Create non-root user — principle of least privilege
RUN useradd -m -u 1000 appuser

# ── Install dependencies ────────────────────────────────────────────────────────
# Copy requirements first to maximise Docker layer cache reuse.
# If requirements.txt hasn't changed, this layer is reused even when source changes.
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
 && pip install --no-cache-dir -r requirements.txt

# ── Copy application source ─────────────────────────────────────────────────────
# DO NOT copy data/ here — data/ is mounted as a volume at runtime (see docker-compose.yml).
# COPYing data/ would:
#   1. Bloat the image by ~50 MB (embeddings.npy alone is ~23 MB)
#   2. Be immediately overwritten by the volume mount anyway
# Populate data/ by running scripts/ BEFORE starting the container.
COPY app/ ./app/

# ── Runtime ─────────────────────────────────────────────────────────────────────
USER appuser
EXPOSE 8000

# Single worker — sentence-transformer model is not fork-safe with multiple workers.
# Scale horizontally (multiple containers) rather than vertically (multiple workers).
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
