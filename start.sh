#!/usr/bin/env bash
# ./start.sh            build image if missing, start server, wait until /health answers
# ./start.sh smoke      run chat, tool-call, and image smoke tests against the running server
# ./start.sh logs       follow the server log
set -euo pipefail
cd "$(dirname "$0")"
[ -f .env ] || { echo "no .env: cp .env.example .env and set MODELS_DIR"; exit 1; }
set -a; . ./.env; set +a

PORT=${PORT:-8000}
NAME=${NAME:-ds41-flash-3x80gb}
IMAGE=${IMAGE:-ds41-flash-3x80gb:latest}

case "${1:-start}" in
  start|restart)
    docker image inspect "$IMAGE" > /dev/null 2>&1 || ./docker/build.sh
    ./serve.sh
    echo "waiting for engine on 127.0.0.1:$PORT (first start loads shards & warms CUDA graphs: ~5-7 min)..."
    for _ in $(seq 1 180); do
      if curl -sf "http://127.0.0.1:$PORT/health" > /dev/null; then
        echo "ready: http://127.0.0.1:$PORT/v1 (model: deepseek-v4.1-flash)"
        exit 0
      fi
      docker ps --format '{{.Names}}' | grep -qx "$NAME" || { echo "server exited:"; docker logs --tail 40 "$NAME"; exit 1; }
      sleep 10
    done
    echo "not ready after 30 min; check: docker logs $NAME"
    exit 1
    ;;
  smoke)
    python3 tools/smoke.py --port "$PORT"
    ;;
  logs)
    docker logs -f "$NAME"
    ;;
  *)
    echo "usage: $0 [start|restart|smoke|logs]"
    exit 1
    ;;
esac
