@echo off
set KB_HOME=%~dp0..
rem KnowBase trace retention: standard traces rolling 30 days, weekly.
rem Formal diagnostic traces are never touched (see backend/app/retention.py).
cd /d %KB_HOME%\backend
"python" -m app.retention cleanup --manifest-dir %KB_HOME%\deploy\retention-manifests >> %KB_HOME%\deploy\retention-manifests\weekly.log 2>&1
