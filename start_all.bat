@echo off
REM KnowBase one-click start: WSL services + API.
REM The Web UI is served by the API itself on port 8000 (no separate 8080 server).
REM Double-click to run, or put in shell:startup for login autostart.
set KB_HOME=%~dp0
for /f "delims=" %%i in ('wsl -d Ubuntu wslpath -a "%~dp0"') do set KB_WSL=%%i

echo [1/2] Starting WSL2 dockerd and containers (PostgreSQL + Qdrant) ...
wsl -d Ubuntu -u root -- sh %KB_WSL%/deploy/start_services.sh

echo [2/2] Starting API + Web UI in a separate window ...
start "KnowBase API" cmd /c wsl -d Ubuntu -u root -- sh %KB_WSL%/deploy/run_api.sh

echo Waiting for API to come up ...
timeout /t 8 /nobreak >nul

echo.
echo ============================================
echo  KnowBase:   http://127.0.0.1:8000
echo  API health: http://127.0.0.1:8000/api/v1/health
echo  Keep the "KnowBase API" window open.
echo ============================================
timeout /t 10 /nobreak >nul
