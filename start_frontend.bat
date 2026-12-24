@echo off
REM KnowBase Web UI (static). Serves index.html on 0.0.0.0:8080 via Python http.server.
set PY=python
set KB_HOME=%~dp0
set KB_ENV=%KB_HOME%deploy\.env
cd /d %KB_HOME%frontend

REM S1-12: generate frontend/config.js from deploy/.env (KB_API_TOKEN) BEFORE
REM starting the server. If .env or the token is missing, fail loudly and do
REM NOT start the server with an empty token.
powershell -NoProfile -Command "$p = $env:KB_ENV; if (-not (Test-Path $p)) { Write-Error 'deploy/.env not found, cannot generate config.js'; exit 1 }; $t = $null; foreach ($line in (Get-Content $p)) { if ($line -match '^\s*KB_API_TOKEN\s*=\s*(.+?)\s*$') { $t = $Matches[1].Trim().Trim([char]34).Trim([char]39); break } }; if (-not $t) { Write-Error 'KB_API_TOKEN not found in deploy/.env, cannot generate config.js'; exit 1 }; Set-Content -Path 'config.js' -Value ('window.KB_API_TOKEN = ' + (ConvertTo-Json $t) + ';') -Encoding utf8; Write-Host 'config.js generated'"
if errorlevel 1 exit /b 1

%PY% -m http.server 8080 --bind 0.0.0.0
