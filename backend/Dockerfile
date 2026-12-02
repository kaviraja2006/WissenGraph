# Build from the repository root:  docker build -f backend/Dockerfile .
FROM python:3.12-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore FASTEMBED_CACHE_PATH=/opt/fastembed

COPY backend/requirements.txt backend/requirements.txt
RUN pip install --no-cache-dir -r backend/requirements.txt

# Download the embedding model at build time so the container starts offline.
RUN python -c "from fastembed import TextEmbedding; TextEmbedding('BAAI/bge-small-en-v1.5')"

COPY backend backend
COPY data data

EXPOSE 8000
# Load the graph and vectors (idempotent, from the committed local vector cache), then serve.
CMD ["sh", "-c", "python backend/ingest.py --cache-only --cache-path data/kb_embeddings_local.json && uvicorn app.main:app --app-dir backend --host 0.0.0.0 --port 8000"]
