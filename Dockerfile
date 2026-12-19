FROM node:24-slim AS frontend
WORKDIR /build
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

FROM python:3.11-slim
RUN apt-get update \
    && apt-get install -y --no-install-recommends tesseract-ocr \
    && rm -rf /var/lib/apt/lists/*
RUN useradd --create-home app && install -d -o app -g app /data /opt/models

WORKDIR /srv/backend
COPY backend/requirements.txt backend/constraints.txt ./
# The CPU build of torch avoids several gigabytes of unused GPU libraries.
RUN pip install --no-cache-dir -r requirements.txt -c constraints.txt \
    --extra-index-url https://download.pytorch.org/whl/cpu

USER app
# Ship the embedding model, so starting does not depend on downloading it.
ENV HF_HOME=/opt/models
RUN python -c "from sentence_transformers import SentenceTransformer as S; S('sentence-transformers/all-MiniLM-L6-v2')"

COPY backend/app ./app
COPY --from=frontend /build/dist /srv/frontend/dist

ENV HOST=0.0.0.0 PORT=8010 DATA_DIR=/data PYTHONUNBUFFERED=1
VOLUME /data
EXPOSE 8010
HEALTHCHECK --start-period=60s CMD ["python", "-c", "import os, urllib.request as r; r.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/api/health', timeout=5)"]
CMD ["python", "-m", "app"]
