@echo off
REM KnowBase API launcher (WSL2, port 8000).
for /f "delims=" %%i in ('wsl -d Ubuntu wslpath -a "%~dp0"') do set KB_WSL=%%i
echo Starting KnowBase API (WSL2, port 8000) ...
wsl -d Ubuntu -u root -- sh %KB_WSL%/deploy/run_api.sh
