#!/bin/sh
# KnowBase M1 修复：PG18 挂载路径 + Qdrant 健康检查工具。
set -u
OUT=/path/to/KnowBase/knowbase/deploy/fix.log
COMPOSE=/path/to/KnowBase/knowbase/deploy/docker-compose.yml
: > "$OUT"
log() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$OUT"; }

log "=== probing qdrant image tools ==="
QTOOL=$(docker run --rm --entrypoint sh qdrant/qdrant:v1.20.4 -c 'for t in curl wget bash; do command -v $t && break; done' 2>/dev/null | head -1)
log "qdrant available health tool: ${QTOOL:-NONE}"

if [ -n "$QTOOL" ] && [ "$QTOOL" != "NONE" ]; then
  if [ "$QTOOL" = "curl" ]; then
    HC='["CMD-SHELL","curl -sf http://localhost:6333/healthz > /dev/null"]'
  elif [ "$QTOOL" = "wget" ]; then
    HC='["CMD-SHELL","wget -q --spider http://localhost:6333/healthz"]'
  else
    HC='["CMD-SHELL","bash -c \"exec 3<>/dev/tcp/localhost/6333\""]'
  fi
else
  # 无工具：用 qdrant 自带入口的健康端点不可达时，退化为进程存活检查
  HC='["CMD-SHELL","pgrep qdrant > /dev/null"]'
fi
log "healthcheck: $HC"

log "=== rewriting compose ==="
cat > "$COMPOSE" <<EOF
services:
  postgres:
    image: \${PG_IMAGE:-postgres:18-alpine}
    container_name: kb-postgres
    restart: unless-stopped
    environment:
      POSTGRES_DB: knowbase
      POSTGRES_USER: knowbase
      POSTGRES_PASSWORD: \${PG_PASSWORD:-changeme}
    volumes:
      - pgdata:/var/lib/postgresql
    ports:
      - "127.0.0.1:5432:5432"
    healthcheck:
      test: ["CMD-SHELL", "pg_isready -U knowbase -d knowbase"]
      interval: 5s
      timeout: 3s
      retries: 12
    networks:
      - kb-net

  qdrant:
    image: \${QDRANT_IMAGE:-qdrant/qdrant:v1.20.4}
    container_name: kb-qdrant
    restart: unless-stopped
    volumes:
      - qdrant_data:/qdrant/storage
    ports:
      - "127.0.0.1:6333:6333"
    healthcheck:
      test: $HC
      interval: 5s
      timeout: 3s
      retries: 12
    networks:
      - kb-net

volumes:
  pgdata:
  qdrant_data:

networks:
  kb-net:
    driver: bridge
EOF
log "compose rewritten"

log "=== recreating containers/volumes ==="
cd /path/to/KnowBase/knowbase/deploy
docker compose down -v >>"$OUT" 2>&1 || log "down -v warning"
docker compose up -d >>"$OUT" 2>&1 || { log "FATAL compose up"; echo FAILED > /path/to/KnowBase/knowbase/deploy/setup.done; exit 1; }
log "containers recreated"

log "=== waiting for health ==="
PG_H=unknown; QD_H=unknown
for i in $(seq 1 45); do
  PG_H=$(docker inspect --format='{{.State.Health.Status}}' kb-postgres 2>/dev/null || echo unknown)
  QD_H=$(docker inspect --format='{{.State.Health.Status}}' kb-qdrant 2>/dev/null || echo unknown)
  [ "$PG_H" = "healthy" ] && [ "$QD_H" = "healthy" ] && break
  sleep 2
done
log "postgres=$PG_H qdrant=$QD_H (after $i checks)"
docker compose ps >>"$OUT" 2>&1

log "=== functional verification ==="
if [ "$PG_H" = "healthy" ]; then
  docker exec kb-postgres psql -U knowbase -d knowbase -c "SELECT version();" >>"$OUT" 2>&1 && log "PG query OK" || log "PG query FAILED"
fi
if curl -sf http://127.0.0.1:6333/healthz >>"$OUT" 2>&1; then log "Qdrant host healthz OK"; else log "Qdrant host healthz FAILED"; fi
curl -sf http://127.0.0.1:6333/collections >>"$OUT" 2>&1 || true

if [ "$PG_H" = "healthy" ] && [ "$QD_H" = "healthy" ]; then
  echo COMPLETE > /path/to/KnowBase/knowbase/deploy/setup.done
  log "=== M1 COMPLETE ==="
else
  echo FAILED > /path/to/KnowBase/knowbase/deploy/setup.done
  log "=== M1 FAILED ==="
  docker logs kb-postgres >>"$OUT" 2>&1 || true
fi
