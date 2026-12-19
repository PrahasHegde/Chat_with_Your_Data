#!/bin/sh
# Builds the UI and downloads the embedding model, so both ship with the function.
set -eu
if [ "${VERCEL_SUPPORT_LARGE_FUNCTIONS:-}" != 1 ]; then
  echo "Quillo is larger than a standard function. In the Vercel project, open Settings >"
  echo "Environment Variables, add VERCEL_SUPPORT_LARGE_FUNCTIONS with the value 1, and redeploy."
  exit 1
fi
npm --prefix frontend ci --no-audit --no-fund
npm --prefix frontend run build
cd backend
APP_PASSWORD='' MODELS_DIR=models python -m app.services.embeddings
