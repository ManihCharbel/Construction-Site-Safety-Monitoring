FROM python:3.11-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
COPY pyproject.toml ./
COPY edge_camera ./edge_camera
COPY site_server ./site_server
COPY eval ./eval
COPY demo ./demo
RUN pip install --no-cache-dir . && useradd --create-home safety \
    && mkdir -p /data && chown safety:safety /data
USER safety
ENV SITE_SAFETY_DATA=/data/hub
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"
CMD ["uvicorn", "site_server.app:app", "--host", "0.0.0.0", "--port", "8000"]
