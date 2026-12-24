@echo off
REM KnowBase 一键启动：基础设施 + API + Web UI
REM 双击运行即可；也可放进 shell:startup 实现登录后自启。
set KB_HOME=%~dp0
for /f "delims=" %%i in ('wsl -d Ubuntu wslpath -a "%~dp0"') do set KB_WSL=%%i

echo [1/3] Starting WSL2 dockerd and containers (PostgreSQL + Qdrant) ...
wsl -d Ubuntu -u root -- sh %KB_WSL%/deploy/start_services.sh

echo [2/3] Starting API in a separate window ...
start "KnowBase API" cmd /c "%KB_HOME%start_backend.bat"

echo Waiting for API to come up ...
timeout /t 8 /nobreak >nul

echo [3/3] Starting Web UI ...
start "KnowBase UI" /min cmd /c "%KB_HOME%start_frontend.bat"

echo.
echo ============================================
echo  KnowBase started: http://127.0.0.1:8080
echo  API health:       http://127.0.0.1:8000/api/v1/health
echo  Keep the "KnowBase API" window open.
echo ============================================
timeout /t 10 /nobreak >nul
