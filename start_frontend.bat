@echo off
REM KnowBase Web UI (static). Serves index.html on 127.0.0.1:8080 via Python http.server.
set PY=python
cd /d C:\path\to\KnowBase\knowbase\frontend
%PY% -m http.server 8080 --bind 127.0.0.1
