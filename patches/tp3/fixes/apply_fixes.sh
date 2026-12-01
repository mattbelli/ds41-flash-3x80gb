#!/usr/bin/env bash
# Addendum-1 fixes for TP3 (CPU audit after window 3), applied to an image's site-packages. Each patch checks its
# anchors first (--check), then applies; all are idempotent. Used by Dockerfile.tp3-r3 and by
# ctest/run_ctest.sh --apply (to test fixes before an image build).
#   apply_fixes.sh <site-packages dir> [vocab,experts]
set -euo pipefail
SP=$1
D=$(cd "$(dirname "$0")/.." && pwd)
ONLY=${2:-vocab,experts}   # optional: comma list of fixes to apply (default all; used to replay single failures)
declare -A P=([vocab]="$D/vocab/patch_vocab_pad.py" [experts]="$D/experts/patch_moe_tp_experts.py")
for f in ${ONLY//,/ }; do
  p=${P[$f]}
  python3 "$p" "$SP" --check
  python3 "$p" "$SP"
done
python3 -m py_compile "$SP/vllm/model_executor/layers/vocab_parallel_embedding.py" "$SP/vllm/models/deepseek_v4/nvidia/model.py"
echo "apply_fixes: done"
