@echo off
REM KnowBase API launcher.
REM IMPORTANT: run inside WSL2 via Windows Python interop, so that
REM 127.0.0.1:5432 / 6333 resolve to the Docker container ports.
REM Running uvicorn directly on the Windows side leaves postgres/qdrant unreachable.
echo Starting KnowBase API (WSL2, port 8000) ...
wsl -d Ubuntu -u root -- sh /path/to/KnowBase/knowbase/deploy/run_api.sh
