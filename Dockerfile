# NOT built by the author (no Docker on the build machine). Review before use.
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HOME=/models PYTHONPATH=/app/src \
    HGR_STATE_DIR=/tmp/hgr HGR_EMBEDDER=auto
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt azure-storage-blob azure-cosmos
# bake the embedding model into the image: the app loads it with local_files_only=True
RUN python -c "from huggingface_hub import snapshot_download; snapshot_download('BAAI/bge-base-en-v1.5')"
COPY src ./src
COPY data ./data
COPY tests/red_team ./tests/red_team
RUN useradd -m app && chown -R app /app /models
USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/health')"
CMD ["python", "-m", "uvicorn", "hgrag.api:app_factory", "--factory", "--host", "0.0.0.0", "--port", "8000"]
