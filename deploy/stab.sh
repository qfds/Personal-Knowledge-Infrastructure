#!/bin/sh
KB_HOME="${KB_HOME:-$(cd "$(dirname "$0")/.." && pwd)}"
OUT=$KB_HOME/deploy/stab.txt
: > "$OUT"
echo "uptime: $(uptime)" >> "$OUT"
echo "dockerd pid: $(pgrep -f dockerd | head -1)" >> "$OUT"
echo "postgres started: $(docker inspect --format '{{.State.StartedAt}}' kb-postgres)" >> "$OUT"
echo "postgres status: $(docker inspect --format '{{.State.Status}}' kb-postgres)" >> "$OUT"
echo "now: $(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$OUT"
echo '--- 30s stability watch ---' >> "$OUT"
sleep 30
echo "postgres status after 30s: $(docker inspect --format '{{.State.Status}}' kb-postgres)" >> "$OUT"
echo "postgres started after: $(docker inspect --format '{{.State.StartedAt}}' kb-postgres)" >> "$OUT"
echo "dockerd pid after: $(pgrep -f dockerd | head -1)" >> "$OUT"
echo END >> "$OUT"
