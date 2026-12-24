#!/bin/sh
KB_HOME="${KB_HOME:-$(cd "$(dirname "$0")/.." && pwd)}"
# Idempotent: start dockerd if needed, then bring up KnowBase compose services.
if ! docker info >/dev/null 2>&1; then
  nohup dockerd >/var/log/dockerd.log 2>&1 &
  for i in $(seq 1 30); do docker info >/dev/null 2>&1 && break; sleep 1; done
fi
if docker info >/dev/null 2>&1; then
  cd $KB_HOME/deploy
  docker compose up -d
else
  echo "dockerd failed to start; see /var/log/dockerd.log" >&2
  exit 1
fi
