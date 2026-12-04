# syntax=docker/dockerfile:1
# Build from the repository root: docker build -f edge_camera/Dockerfile .
# Buildx selects the ARM64 base and native wheels for --platform linux/arm64.
FROM python:3.11-slim-bookworm AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg libgomp1 libstdc++6 \
    && rm -rf /var/lib/apt/lists/*
COPY pyproject.toml ./
COPY edge_camera/ ./edge_camera/
COPY site_server/ ./site_server/
COPY eval/ ./eval/
COPY demo/ ./demo/
COPY configs/ ./configs/
COPY scripts/retry_uploads.py ./scripts/retry_uploads.py

# Use prebuilt native wheels: no compiler, PyTorch or training/export stack.
RUN python -m pip install --only-binary=:all: ".[onnx]" "ncnn>=1.0.20240410" \
    && python -m pip check \
    && python -c "import cv2, ncnn, onnxruntime; import edge_camera.run, edge_camera.node" \
    && mkdir -p /data/evidence /data/logs /app/weights /footage

ENTRYPOINT ["python", "-m", "edge_camera.run"]
CMD ["--help"]

# CI-only image: ONNX creates tiny synthetic models, never shipped in runtime.
FROM runtime AS smoke
RUN python -m pip install --only-binary=:all: "onnx>=1.16,<2"
COPY scripts/docker_smoke.py /app/scripts/docker_smoke.py
COPY scripts/docker_pipeline_smoke.py /app/scripts/docker_pipeline_smoke.py
ENTRYPOINT ["python", "/app/scripts/docker_smoke.py"]
CMD []

# Keep an unqualified build pointed at the lightweight runtime, not the test image.
FROM runtime AS final
