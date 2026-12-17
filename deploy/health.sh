#!/bin/sh
OUT=/path/to/KnowBase/knowbase/deploy/health.txt
: > "$OUT"
docker ps -a --format '{{.Names}} | {{.Status}}' >> "$OUT" 2>&1
echo '--- health ---' >> "$OUT"
docker inspect --format '{{.Name}} health={{.State.Health.Status}}' kb-postgres kb-qdrant >> "$OUT" 2>&1
echo '--- ports ---' >> "$OUT"
ss -tlnp 2>/dev/null | grep -E '5432|6333' >> "$OUT" 2>&1
echo 'END' >> "$OUT"
