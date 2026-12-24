#!/bin/sh
KB_HOME="${KB_HOME:-$(cd "$(dirname "$0")/.." && pwd)}"
OUT=$KB_HOME/deploy/events.txt
: > "$OUT"
echo '--- recent container events ---' >> "$OUT"
docker events --since 10m --until 0s --filter 'container=kb-postgres' --format '{{.Time}} {{.Action}} {{.Actor.Attributes.name}}' >> "$OUT" 2>&1
echo '--- inspect restart policy & state ---' >> "$OUT"
docker inspect --format 'RestartPolicy={{.HostConfig.RestartPolicy.Name}} Restarts={{.RestartCount}} OOMKilled={{.State.OOMKilled}} ExitCode={{.State.ExitCode}} Error={{.State.Error}}' kb-postgres >> "$OUT" 2>&1
echo '--- current status ---' >> "$OUT"
docker ps -a --format '{{.Names}} {{.Status}}' >> "$OUT" 2>&1
echo '--- memory ---' >> "$OUT"
free -h >> "$OUT" 2>&1
echo 'END' >> "$OUT"
