@echo off
set KB_HOME=%~dp0..
rem KnowBase trace capacity monthly check: report only, never auto-shorten.
cd /d %KB_HOME%\backend
"python" -m app.retention capacity --out %KB_HOME%\deploy\retention-manifests\capacity-latest.json >> %KB_HOME%\deploy\retention-manifests\monthly.log 2>&1
