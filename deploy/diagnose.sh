#!/bin/sh
KB_HOME="${KB_HOME:-$(cd "$(dirname "$0")/.." && pwd)}"
# KnowBase M1 诊断：收集容器日志/状态，尝试常见修复，输出诊断文件。
set -u
OUT=$KB_HOME/deploy/diagnose.log
: > "$OUT"
log() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$OUT"; }

log "=== container status ==="
docker ps -a >>"$OUT" 2>&1
log "=== postgres logs ==="
docker logs kb-postgres >>"$OUT" 2>&1 || true
log "=== qdrant logs ==="
docker logs kb-qdrant >>"$OUT" 2>&1 || true
log "=== qdrant health check probe ==="
docker exec kb-qdrant wget -qO- http://localhost:6333/healthz >>"$OUT" 2>&1 || log "wget healthz failed inside qdrant"
log "=== host curl qdrant ==="
curl -sf http://127.0.0.1:6333/healthz >>"$OUT" 2>&1 && log "host curl healthz OK" || log "host curl healthz FAILED"
log "=== ports ==="
ss -tlnp 2>/dev/null | grep -E '5432|6333' >>"$OUT" || true
log "=== DONE ==="
