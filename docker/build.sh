#!/usr/bin/env bash
# Build the ds41-flash-3x80gb serving image from source (no GPU required during build).
# First build compiles the sm_80 CUDA extensions (~20-35 min depending on CPU cores).
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f .env ] && set -a && . ./.env && set +a

IMAGE=${IMAGE:-ds41-flash-3x80gb:latest}
MAX_JOBS=${MAX_JOBS:-10}

DOCKER_BUILDKIT=1 docker build \
  --build-arg "MAX_JOBS=${MAX_JOBS}" \
  -f docker/Dockerfile \
  -t "$IMAGE" \
  .
echo "Built $IMAGE"
