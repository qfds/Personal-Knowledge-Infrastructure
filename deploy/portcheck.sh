#!/bin/sh
KB_HOME="${KB_HOME:-$(cd "$(dirname "$0")/.." && pwd)}"
OUT=$KB_HOME/deploy/portcheck.txt
: > "$OUT"
echo "pg_isready: $(docker exec kb-postgres pg_isready -U knowbase -d knowbase 2>&1)" >> "$OUT"
echo "wsl localhost 5432: $( (echo > /dev/tcp/127.0.0.1/5432) 2>&1 && echo OPEN || echo CLOSED)" >> "$OUT"
echo "wsl localhost 6333: $( (echo > /dev/tcp/127.0.0.1/6333) 2>&1 && echo OPEN || echo CLOSED)" >> "$OUT"
docker ps --format '{{.Names}} {{.Status}}' >> "$OUT" 2>&1
echo END >> "$OUT"
