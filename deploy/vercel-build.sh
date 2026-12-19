#!/bin/sh
# Builds the UI and downloads the embedding model, so both ship with the function.
set -eu
npm --prefix frontend ci --no-audit --no-fund
npm --prefix frontend run build
cd backend
APP_PASSWORD='' MODELS_DIR=models python -m app.services.embeddings
