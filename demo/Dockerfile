# syntax=docker/dockerfile:1
# The API and the officer dashboard in one image: the hub, and the node's pipeline on uploaded
# photos and videos, on one port. The models come from the v1.0 release, never from git.
# Build from the repository root:
#   python -m scripts.fetch_release --only node
#   docker build -f demo/Dockerfile -t site-safety .
#   docker run --rm -p 8000:8000 site-safety      # dashboard /site, API /docs
FROM python:3.11-slim-bookworm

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
RUN python -m pip install --only-binary=:all: ".[demo]" && python -m pip check

COPY weights/detector/export/yoloe26n_v2_800_ncnn_model/ ./weights/detector/export/yoloe26n_v2_800_ncnn_model/
COPY weights/ppe/chd.onnx weights/ppe/chd.json ./weights/ppe/

# uid 1000 is the user Hugging Face Spaces runs a container as
RUN useradd --create-home --uid 1000 safety && mkdir -p /data && chown safety:safety /data
USER safety
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"
# python -m runs the copies in /app, so the configs and models resolve there
CMD ["python", "-m", "demo", "--host", "0.0.0.0", "--port", "8000", "--hub-data", "/data/hub", "--no-browser"]
