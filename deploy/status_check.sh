#!/bin/sh
KB_HOME="${KB_HOME:-$(cd "$(dirname "$0")/.." && pwd)}"
OUT=$KB_HOME/deploy/status.txt
: > "$OUT"
echo "TIME=$(date -u +%H:%M:%S)" >> "$OUT"
echo "DOCKER_INFO=$(docker info --format '{{.ServerVersion}}' 2>&1)" >> "$OUT"
docker ps -a --format 'CONTAINER={{.Names}} STATUS={{.Status}} HEALTH={{.State.Health.Status}}' >> "$OUT" 2>&1
echo -n "QDRANT_HTTP=" >> "$OUT"; curl -s -o /dev/null -w '%{http_code}\n' http://127.0.0.1:6333/healthz >> "$OUT" 2>&1
echo -n "PG_QUERY=" >> "$OUT"; docker exec kb-postgres psql -U knowbase -d knowbase -t -c 'SELECT 1;' >> "$OUT" 2>&1
echo "END" >> "$OUT"
