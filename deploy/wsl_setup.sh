#!/bin/sh
# KnowBase M1：在 WSL2 Ubuntu 内一次性完成 Docker Engine 安装 + 服务启动 + 健康检查。
# 以 root 运行（wsl -d Ubuntu -u root -- sh knowbase/deploy/wsl_setup.sh）。
# 所有输出写入 /path/to/KnowBase/knowbase/deploy/setup.log，
# 便于从 Windows 侧读取，避免重复越权调用。
set -u
LOG=/path/to/KnowBase/knowbase/deploy/setup.log
DONE=/path/to/KnowBase/knowbase/deploy/setup.done
: > "$LOG"
log() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$LOG"; }
fail() { log "FATAL: $*"; echo "FAILED" > "$DONE"; exit 1; }

log "=== KnowBase M1 WSL Docker setup start ==="
log "OS: $(. /etc/os-release && echo $PRETTY_NAME) | kernel $(uname -r)"

# 1. 前置软件
log "--- installing prerequisites ---"
DEBIAN_FRONTEND=noninteractive apt-get update -qq >>"$LOG" 2>&1 || fail "apt-get update"
DEBIAN_FRONTEND=noninteractive apt-get install -y -qq ca-certificates curl gnupg wget >>"$LOG" 2>&1 || fail "apt install prerequisites"
log "prerequisites OK"

# 2. Docker 官方源（已部分配置则幂等）
log "--- configuring Docker apt repository ---"
install -m 0755 -d /etc/apt/keyrings >>"$LOG" 2>&1
curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc >>"$LOG" 2>&1 || fail "download docker GPG key"
chmod a+r /etc/apt/keyrings/docker.asc
CODENAME=$(. /etc/os-release && echo "$VERSION_CODENAME")
ARCH=$(dpkg --print-architecture)
echo "deb [arch=$ARCH signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/ubuntu $CODENAME stable" > /etc/apt/sources.list.d/docker.list
apt-get update -qq >>"$LOG" 2>&1 || fail "apt update after docker repo"
log "docker repo OK ($CODENAME/$ARCH)"

# 3. 安装 Docker Engine + compose 插件
log "--- installing Docker Engine ---"
DEBIAN_FRONTEND=noninteractive apt-get install -y -qq docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin >>"$LOG" 2>&1 || fail "apt install docker engine"
docker --version >>"$LOG" 2>&1 || fail "docker --version"
docker compose version >>"$LOG" 2>&1 || fail "docker compose version"
log "docker engine OK"

# 4. 启动 dockerd（WSL2 无 systemd，直接后台启动）
log "--- starting dockerd ---"
if ! docker info >/dev/null 2>&1; then
  nohup dockerd >/var/log/dockerd.log 2>&1 &
  for i in $(seq 1 30); do
    docker info >/dev/null 2>&1 && break
    sleep 1
  done
fi
docker info >>"$LOG" 2>&1 || { log "dockerd log tail:"; tail -30 /var/log/dockerd.log >>"$LOG" 2>&1; fail "dockerd not running"; }
log "dockerd OK"

# 5. 探测可用的 PostgreSQL / Qdrant 稳定镜像 tag（设计文档版本号已核实为错误）
log "--- probing image tags ---"
# Docker Hub registry v2 API: anonymous token + tags list
TOKEN=$(wget -qO- "https://auth.docker.io/token?service=registry.docker.io&scope=repository:library/postgres:pull" | sed -n 's/.*"token":"\([^"]*\)".*/\1/p')
PG_TAGS=$(wget -qO- --header="Authorization: Bearer $TOKEN" "https://registry-1.docker.io/v2/library/postgres/tags/list" 2>/dev/null | tr ',' '\n' | grep -o '"1[5-8][0-9]*-alpine"' | tr -d '"' | sort -V | tail -1)
[ -z "$PG_TAGS" ] && PG_TAGS="17-alpine"
TOKEN2=$(wget -qO- "https://auth.docker.io/token?service=registry.docker.io&scope=repository:qdrant/qdrant:pull" | sed -n 's/.*"token":"\([^"]*\)".*/\1/p')
QDRANT_TAGS=$(wget -qO- --header="Authorization: Bearer $TOKEN2" "https://registry-1.docker.io/v2/qdrant/qdrant/tags/list" 2>/dev/null | tr ',' '\n' | grep -o '"v1\.[0-9]*\.[0-9]*"' | tr -d '"' | sort -V | tail -1)
[ -z "$QDRANT_TAGS" ] && QDRANT_TAGS="v1.15.4"
log "PG_IMAGE=postgres:$PG_TAGS | QDRANT_IMAGE=qdrant/qdrant:$QDRANT_TAGS"

# 6. 写入 .env
cat > /path/to/KnowBase/knowbase/deploy/.env <<EOF
PG_IMAGE=postgres:$PG_TAGS
QDRANT_IMAGE=qdrant/qdrant:$QDRANT_TAGS
PG_PASSWORD=changeme
EOF
log ".env written"

# 7. 拉取镜像并启动 compose
log "--- pulling images and starting services ---"
cd /path/to/KnowBase/knowbase/deploy >>"$LOG" 2>&1 || fail "cd deploy"
docker compose pull >>"$LOG" 2>&1 || fail "docker compose pull"
docker compose up -d >>"$LOG" 2>&1 || fail "docker compose up"
log "compose up issued"

# 8. 等待健康检查通过
log "--- waiting for health ---"
for i in $(seq 1 60); do
  PG_H=$(docker inspect --format='{{.State.Health.Status}}' kb-postgres 2>/dev/null || echo unknown)
  QD_H=$(docker inspect --format='{{.State.Health.Status}}' kb-qdrant 2>/dev/null || echo unknown)
  if [ "$PG_H" = "healthy" ] && [ "$QD_H" = "healthy" ]; then
    log "both services healthy (attempt $i)"
    break
  fi
  sleep 2
done
docker compose ps >>"$LOG" 2>&1 || true
log "postgres health=$PG_H qdrant health=$QD_H"

# 9. 功能验证
log "--- functional checks ---"
docker exec kb-postgres psql -U knowbase -d knowbase -c "SELECT version();" >>"$LOG" 2>&1 || fail "postgres version query"
curl -sf http://127.0.0.1:6333/healthz >>"$LOG" 2>&1 || fail "qdrant healthz"
curl -sf http://127.0.0.1:6333/collections >>"$LOG" 2>&1 || log "qdrant collections check nonfatal"
log "functional checks OK"

echo "COMPLETE" > "$DONE"
log "=== M1 setup COMPLETE ==="
