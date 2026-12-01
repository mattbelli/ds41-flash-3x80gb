#!/usr/bin/env bash
# Stop the server cleanly (graceful shutdown; avoid kill -9 on multi-GPU vLLM).
set -euo pipefail
cd "$(dirname "$0")"
[ -f .env ] && set -a && . ./.env && set +a
docker stop -t 120 "${NAME:-ds41-flash-3x80gb}"
