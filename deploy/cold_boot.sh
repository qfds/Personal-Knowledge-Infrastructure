#!/bin/sh
# KnowBase cold-boot verification (run via wsl -u root sh cold_boot.sh)
LOG=/path/to/KnowBase/knowbase/deploy/cold_boot.log
log() { echo "[$(date -u +%H:%M:%S)] $*" >> "$LOG"; }
log "inner: starting dockerd"
if ! docker info >/dev/null 2>&1; then
  nohup dockerd >/var/log/dockerd.log 2>&1 &
  for i in $(seq 1 30); do docker info >/dev/null 2>&1 && break; sleep 1; done
fi
if ! docker info >/dev/null 2>&1; then
  log "dockerd FAILED"
  tail -20 /var/log/dockerd.log >> "$LOG"
  exit 1
fi
cd /path/to/KnowBase/knowbase/deploy
docker compose up -d >> "$LOG" 2>&1
i=0; PG=unknown; QD=unknown
for i in $(seq 1 45); do
  PG=$(docker inspect --format='{{.State.Health.Status}}' kb-postgres 2>/dev/null || echo unknown)
  QD=$(docker inspect --format='{{.State.Health.Status}}' kb-qdrant 2>/dev/null || echo unknown)
  [ "$PG" = "healthy" ] && [ "$QD" = "healthy" ] && break
  sleep 2
done
log "cold boot health: postgres=$PG qdrant=$QD (checks=$i)"
if curl -sf http://127.0.0.1:6333/healthz >> "$LOG" 2>&1; then log "qdrant host OK"; else log "qdrant host FAILED"; fi
docker exec kb-postgres psql -U knowbase -d knowbase -c "SELECT 1;" >> "$LOG" 2>&1 && log "postgres query OK" || log "postgres query FAILED"
