# syntax=docker/dockerfile:1
# cpu - Phase 0/1 data work and tests:   docker build --target cpu -t grpo-tool-calling:cpu .
# gpu - Phase 2+ training (defined later, after the Phase 1 GPU stack is pinned on gpu-node-1)
FROM python:3.11-slim AS cpu
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 HF_HUB_DISABLE_TELEMETRY=1
RUN apt-get update && apt-get install -y --no-install-recommends make && rm -rf /var/lib/apt/lists/*
WORKDIR /work
COPY requirements-cpu.txt .
RUN pip install -r requirements-cpu.txt
COPY pyproject.toml Makefile ./
COPY configs configs
COPY src src
COPY scripts scripts
COPY tests tests
# data/ is mounted at run time, never baked into the image
CMD ["python", "-m", "pytest", "-q"]
