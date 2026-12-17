# KnowBase M1 冷启动验证：关闭 WSL -> 重启 dockerd -> 启动 compose -> 健康检查。
$log = "C:\path\to\KnowBase\knowbase\deploy\cold_boot.log"
function L($m) { "$(Get-Date -Format HH:mm:ss) $m" | Tee-Object -FilePath $log -Append }
L "=== cold boot start ==="
L "shutting down WSL..."
wsl --shutdown 2>&1 | Tee-Object -FilePath $log -Append
Start-Sleep -Seconds 5
L "=== starting dockerd + compose in WSL ==="
$inner = @'
set -u
LOG=/path/to/KnowBase/knowbase/deploy/cold_boot.log
echo "[$(date -u +%H:%M:%S)] inner: starting dockerd" >> "$LOG"
if ! docker info >/dev/null 2>&1; then
  nohup dockerd >/var/log/dockerd.log 2>&1 &
  for i in $(seq 1 30); do docker info >/dev/null 2>&1 && break; sleep 1; done
fi
docker info >/dev/null 2>&1 || { echo "dockerd FAILED" >> "$LOG"; tail -20 /var/log/dockerd.log >> "$LOG"; exit 1; }
cd /path/to/KnowBase/knowbase/deploy
docker compose up -d >> "$LOG" 2>&1
for i in $(seq 1 45); do
  PG=$(docker inspect --format='{{.State.Health.Status}}' kb-postgres 2>/dev/null)
  QD=$(docker inspect --format='{{.State.Health.Status}}' kb-qdrant 2>/dev/null)
  [ "$PG" = "healthy" ] && [ "$QD" = "healthy" ] && break
  sleep 2
done
echo "[$(date -u +%H:%M:%S)] cold boot health: postgres=$PG qdrant=$QD (checks=$i)" >> "$LOG"
curl -sf http://127.0.0.1:6333/healthz >> "$LOG" 2>&1 && echo "qdrant host OK" >> "$LOG" || echo "qdrant host FAILED" >> "$LOG"
'@
wsl -d Ubuntu -u root -- sh -c $inner 2>&1 | Tee-Object -FilePath $log -Append
L "=== cold boot script returned ==="
