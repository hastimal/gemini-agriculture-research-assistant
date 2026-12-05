# Stage 1: Build wheel and runtime dependencies
FROM python:3.12-slim AS builder

WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

COPY pyproject.toml README.md LICENSE ./
COPY src ./src

RUN pip install --prefix=/install ".[all]"

# Stage 2: Minimal non-root runtime image
FROM python:3.12-slim

WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PATH="/install/bin:${PATH}" \
    PYTHONPATH="/install/lib/python3.12/site-packages:/app/src" \
    AGRI_RESEARCH_MODE="auto"

RUN apt-get update && \
    apt-get install -y --no-install-recommends curl && \
    rm -rf /var/lib/apt/lists/*

RUN groupadd -g 1000 appuser && \
    useradd -u 1000 -g appuser -s /bin/bash -m appuser

COPY --from=builder /install /install
COPY src ./src
COPY agents ./agents
COPY scripts ./scripts
COPY assets ./assets
COPY README.md LICENSE ./

RUN mkdir -p /data/runs /data/adk/artifacts && \
    chown -R appuser:appuser /app /data

USER appuser

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD curl -fsS http://localhost:8080/_stcore/health || exit 1

ENTRYPOINT ["streamlit", "run", "src/agriculture_research/app.py", "--server.address=0.0.0.0", "--server.port=8080", "--server.headless=true"]
