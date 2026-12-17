@echo off
REM KnowBase: start WSL dockerd and containers after Windows login.
REM Install: place a shortcut to this file in shell:startup (Win+R -> shell:startup).
wsl -d Ubuntu -u root -- sh /path/to/KnowBase/knowbase/deploy/start_services.sh
