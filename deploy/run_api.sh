#!/bin/sh
KB_HOME="${KB_HOME:-$(cd "$(dirname "$0")/.." && pwd)}"
# Start FastAPI inside WSL via Windows Python interop so DB/Qdrant localhost resolves.
PY=python3
cd $KB_HOME/backend
export PYTHONIOENCODING=utf-8
exec "$PY" -m uvicorn app.main:app --host 0.0.0.0 --port 8000
