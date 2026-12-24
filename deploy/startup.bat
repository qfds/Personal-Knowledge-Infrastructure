@echo off
REM KnowBase: start WSL dockerd and containers after Windows login.
for /f "delims=" %%i in ('wsl -d Ubuntu wslpath -a "%~dp0.."') do set KB_WSL=%%i
wsl -d Ubuntu -u root -- sh %KB_WSL%/deploy/start_services.sh
