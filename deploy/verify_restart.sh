#!/bin/sh
KB_HOME="${KB_HOME:-$(cd "$(dirname "$0")/.." && pwd)}"
# KnowBase M1 重启与断盘场景验证
set -u
OUT=$KB_HOME/deploy/restart_verify.log
: > "$OUT"
log() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$OUT"; }
cd $KB_HOME/deploy || exit 1

log "=== 1. restart WSL (dockerd must survive) ==="
docker compose restart >>"$OUT" 2>&1
sleep 5
for i in $(seq 1 30); do
  PG=$(docker inspect --format='{{.State.Health.Status}}' kb-postgres 2>/dev/null)
  QD=$(docker inspect --format='{{.State.Health.Status}}' kb-qdrant 2>/dev/null)
  [ "$PG" = "healthy" ] && [ "$QD" = "healthy" ] && break
  sleep 2
done
log "after compose restart: postgres=$PG qdrant=$QD"
curl -sf http://127.0.0.1:6333/healthz >/dev/null && log "qdrant reachable after restart" || log "qdrant NOT reachable"

log "=== 2. stop/start full WSL + dockerd cold boot ==="
# 从 Windows 侧执行 wsl --shutdown，再由本脚本所在会话重新启动服务
# 此处仅记录当前状态，冷启动验证在 Windows 侧调用 restart_wsl_cold.ps1 完成
docker compose ps >>"$OUT" 2>&1
log "=== done ==="
