#!/usr/bin/env bash
# launch_5card_encode.sh - Master launcher for all 5 cards (3x CMP 170HX on serv + 2x V100 on v100).
#
# Prerequisites (must complete first during GPU window):
#   1. ./run_hout_3cmp.sh --window-confirmed          (3x CMP, ~1-2h, covers all 40 layers)
#   2. ./run_capture_hin_3cmp.sh --window-confirmed   (3x CMP, ~7 min, 256 rows = 524K tok)
#
# Usage:
#   ./launch_5card_encode.sh --dry-run
#   ./launch_5card_encode.sh --window-confirmed
set -euo pipefail

ROOT=/home/mbelli/cmp-llm-lab/fitq-pilot
QUEUE=${QUEUE:-$ROOT/queue_pilot6.txt}
MAX_USED_MIB=2048
MODE=""

while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) MODE=dry ;;
    --window-confirmed) MODE=window ;;
    --queue) QUEUE=$2; shift ;;
    -h|--help) sed -n '2,12p' "$0"; exit 0 ;;
    *) echo "unknown option $1"; exit 2 ;;
  esac
  shift
done
[ -n "$MODE" ] || { echo "REFUSING: pass --dry-run or --window-confirmed"; exit 2; }

if [ "$MODE" = "dry" ]; then
  echo "=== 5-CARD ENCODE DRY RUN (CPU only, zero GPU access) ==="
  bad=0
  chk() { if eval "$2" >/dev/null 2>&1; then echo "ok    $1"; else echo "FAIL  $1"; bad=1; fi; }
  chk "queue exists ($QUEUE)" "test -s '$QUEUE'"
  chk "serv sm_80 fitq-cache .so files exist (3/3)" "test \$(ls '$ROOT/fitq-cache/torch_ext'/*/*.so 2>/dev/null | wc -l) -ge 3"
  chk "v100 sm_70 fitq-upstream .cache .so files exist (3/3)" "ssh -o BatchMode=yes v100 'test \$(ls ~/fitq-pilot/fitq-upstream/.cache/torch_ext/*/*.so 2>/dev/null | wc -l) -ge 3'"
  chk "v100 gpujob.py helper present" "ssh -o BatchMode=yes v100 'test -s ~/a4nx-ds41/v100/gpujob.py'"
  chk "all 6 pilot MXFP4 source shards + held-out X_ho exist" "
    for L in 22 27 36 37 38 39; do
      LL=\$(printf %02d \$L); F=\$(printf %05d \$((L+1)))
      (test -s /home/mbelli/a4nx-ds41/data/mxfp4-repack/model-\$F-of-00040.safetensors || test -s /home/mbelli/ds41-custom-pack/mxfp4/model-\$F-of-00040.safetensors) || exit 1
      test -s /home/mbelli/a4nx-ds41/capture/runs/20261124T230143-window/cap/X_L\${LL}_ho.npy || exit 1
    done
  "
  chk "worker scripts syntax check" "bash -n '$ROOT/worker_cmp_fitq.sh' && bash -n '$ROOT/worker_v100_fitq.sh'"
  echo "info  queue entries:"
  sed 's/^/        /' "$QUEUE"
  echo "info  serv GPUs: $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader 2>/dev/null | tr '\n' '; ')"
  echo "info  v100 GPUs: $(ssh -o BatchMode=yes v100 'nvidia-smi --query-gpu=index,memory.used --format=csv,noheader' 2>/dev/null | tr '\n' '; ')"
  [ "$bad" = 0 ] && echo "5-CARD ENCODE DRY RUN OK" || echo "5-CARD ENCODE DRY RUN FAILED"
  exit "$bad"
fi

# ------------------------------------------------------------------ window mode
for g in 0 1 2; do
  used=$(nvidia-smi -i "$g" --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | tr -d ' ' || echo 99999)
  [ "$used" -le "$MAX_USED_MIB" ] || { echo "REFUSING: serv GPU $g holds ${used} MiB (> $MAX_USED_MIB)"; exit 3; }
done
for g in 0 1; do
  used=$(ssh -o BatchMode=yes v100 "nvidia-smi -i $g --query-gpu=memory.used --format=csv,noheader,nounits" 2>/dev/null | tr -d ' ' || echo 99999)
  [ "$used" -le "$MAX_USED_MIB" ] || { echo "REFUSING: v100 GPU $g holds ${used} MiB (> $MAX_USED_MIB)"; exit 3; }
done

# Verify hout & hin exist for every layer in queue
while read -r L _ _; do
  [ -z "${L:-}" ] && continue
  LL=$(printf %02d "$L")
  [ -s "$ROOT/hout/experts/experts-L${LL}.pt" ] || { echo "REFUSING: missing $ROOT/hout/experts/experts-L${LL}.pt"; exit 4; }
  ls "$ROOT/hin/L${LL}"/s*_c*.pt >/dev/null 2>&1 || { echo "REFUSING: missing $ROOT/hin/L${LL}/s*_c*.pt"; exit 4; }
done < "$QUEUE"

rm -f "$ROOT/STOP"
mkdir -p "$ROOT/logs" "$ROOT/claims"

echo "Launching 5 workers (3x CMP 170HX + 2x V100)..."
QUEUE="$QUEUE" bash "$ROOT/worker_cmp_fitq.sh" 0 "0-15" &
P0=$!
QUEUE="$QUEUE" bash "$ROOT/worker_cmp_fitq.sh" 1 "16-31" &
P1=$!
QUEUE="$QUEUE" bash "$ROOT/worker_cmp_fitq.sh" 2 "32-47" &
P2=$!
QUEUE="$QUEUE" bash "$ROOT/worker_v100_fitq.sh" 0 &
P3=$!
QUEUE="$QUEUE" bash "$ROOT/worker_v100_fitq.sh" 1 &
P4=$!

echo "Started 5 workers: CMP=[$P0 $P1 $P2], V100=[$P3 $P4]"
echo "Logs: $ROOT/logs/{cmp-gpu0,cmp-gpu1,cmp-gpu2,v100-gpu0,v100-gpu1}.log"
echo "Touch $ROOT/STOP to stop cleanly after current layers finish."

fail=0
for p in $P0 $P1 $P2 $P3 $P4; do
  wait "$p" || fail=1
done
[ "$fail" = 0 ] && echo "ALL 5 WORKERS EXITED CLEANLY!" || { echo "ONE OR MORE WORKERS FAILED (check $ROOT/logs)"; exit 1; }
