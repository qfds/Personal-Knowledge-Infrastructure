#!/bin/sh
OUT=/path/to/KnowBase/knowbase/deploy/pgdiag.txt
: > "$OUT"
docker ps -a --format '{{.Names}} | {{.Status}}' >> "$OUT" 2>&1
echo '--- PG LOG TAIL ---' >> "$OUT"
docker logs kb-postgres --tail 30 >> "$OUT" 2>&1
echo '--- CONNECTION TEST ---' >> "$OUT"
docker exec kb-postgres psql -U knowbase -d knowbase -t -c 'SELECT count(*) FROM documents;' >> "$OUT" 2>&1
echo 'END' >> "$OUT"
