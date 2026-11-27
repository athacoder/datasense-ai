# ── Stage 1: Builder ──────────────────────────────────────────────────────────
FROM python:3.11-slim AS builder

WORKDIR /app

# Install system deps
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc g++ libffi-dev libssl-dev curl \
    && rm -rf /var/lib/apt/lists/*

# Install Python deps (cached layer)
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

# ── Stage 2: Runtime ──────────────────────────────────────────────────────────
FROM python:3.11-slim

WORKDIR /app

# Copy installed packages from builder
COPY --from=builder /usr/local/lib/python3.11 /usr/local/lib/python3.11
COPY --from=builder /usr/local/bin /usr/local/bin

# Create non-root user
RUN useradd -m -u 1000 datasense \
    && mkdir -p /app/data /app/cache /app/logs /app/reports \
       /tmp/datasense_uploads /tmp/datasense_sessions \
    && chown -R datasense:datasense /app /tmp/datasense_uploads /tmp/datasense_sessions

# Copy application code
COPY --chown=datasense:datasense . .

USER datasense

# Expose Streamlit port (supervisord will use $PORT env var)
EXPOSE 8501

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
  CMD curl -f http://localhost:8000/health || exit 1

# Run both services via supervisord
CMD ["supervisord", "-c", "supervisord.conf"]
