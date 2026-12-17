#!/bin/sh
# Start FastAPI inside WSL via Windows Python interop so DB/Qdrant localhost resolves.
PY=python3
cd /path/to/KnowBase/knowbase/backend
export PYTHONIOENCODING=utf-8
exec "$PY" -m uvicorn app.main:app --host 0.0.0.0 --port 8000
