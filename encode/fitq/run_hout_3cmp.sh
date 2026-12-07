#!/usr/bin/env bash
# run_hout_3cmp.sh - 3-CMP sharded two-sided Fisher H_out builder (fitq.convert.hout) over calib-v2 (128 rows).
#
# Computes all 40 layers (dense + routed experts Rg/Ru/Rd/Ad) using official Morrowmake/fitq:
#   - 3 parallel shards (--block 0/3, 1/3, 2/3) on CMP 170HX GPUs 0, 1, 2
#   - --experts grouped_seq (clamped SwiGLU limit=10.0, exact loop summation order, F.grouped_mm BF16 TC)
#   - --sums split (BF16 tensor-core Gram accumulation with FP32 output + hi/lo split; override HOUT_SUMS=ieee)
#   - CUBLAS_WORKSPACE_CONFIG=:4096:8 (deterministic cuBLAS)
#   - CPU --merge -> /home/mbelli/cmp-llm-lab/fitq-pilot/hout/layer000.pt .. layer039.pt
#   - Extracts lightweight experts-only files hout/experts-L<LL>.pt (~1.3 GiB) for fast v100 rsync.
#
# Usage:
#   ./run_hout_3cmp.sh --dry-run
#   ./run_hout_3cmp.sh --window-confirmed
set -euo pipefail

ROOT=/home/mbelli/cmp-llm-lab/fitq-pilot
FITQ=/home/mbelli/cmp-llm-lab/fitq-upstream
MODEL="$ROOT/ds41-official"
CALIB="$ROOT/calib-v2"
HOUT="$ROOT/hout"
IMAGE=${IMAGE:-ds41-cmp170hx:tp3-opt4}
ROWS=${HOUT_ROWS:-128}
SEED=${HOUT_SEED:-0}
SUMS=${HOUT_SUMS:-split}
MAX_USED_MIB=2048
MODE=""

while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) MODE=dry ;;
    --window-confirmed) MODE=window ;;
    --rows) ROWS=$2; shift ;;
    --sums) SUMS=$2; shift ;;
    -h|--help) sed -n '2,20p' "$0"; exit 0 ;;
    *) echo "unknown option $1"; exit 2 ;;
  esac
  shift
done
[ -n "$MODE" ] || { echo "REFUSING: pass --dry-run (CPU only) or --window-confirmed (GPUs 0,1,2)"; exit 2; }

mkdir -p "$HOUT/logs" "$HOUT/blocks" "$HOUT/work"
LOG="$HOUT/logs/hout-$(date -u +%Y%m%dT%H%M%S)-$MODE.log"
log() { echo "[$(date -u +%H:%M:%S) hout] $*" | tee -a "$LOG"; }

if [ "$MODE" = "dry" ]; then
  log "DRY RUN (CPU only, zero GPU access)"
  bad=0
  chk() { if eval "$2" >>"$LOG" 2>&1; then log "ok    $1"; else log "FAIL  $1"; bad=1; fi; }
  chk "model symlink dir exists" "test -s '$MODEL/model.safetensors.index.json' && test -s '$MODEL/config.json'"
  chk "calib-v2 tokens & manifest exist" "test -s '$CALIB/tokens.pt' && test -s '$CALIB/manifest.json'"
  chk "fitq-upstream hout.py exists" "test -s '$FITQ/fitq/convert/hout.py'"
  chk "image $IMAGE exists" "docker image inspect '$IMAGE' >/dev/null"
  chk "fitq.convert.hout CLI & block math check (CPU container)" "
    docker run --rm --network none --entrypoint '' -u $(id -u):$(id -g) \
      -e HOME=/tmp -e CUDA_VISIBLE_DEVICES='' -e PYTHONPATH=/fitq \
      -v '$FITQ:/fitq:ro' -v '$MODEL:/model:ro' -v '$CALIB:/calib:ro' \
      -v /home/mbelli:/home/mbelli:ro \
      '$IMAGE' python3 -c \"
import torch
from fitq.convert import hout
from fitq.convert.settings import for_model
st = for_model('/model')
ids, text = hout.text_rows('/calib', None, '/model', $ROWS, None, None)
assert ids.shape == ($ROWS, 2048), ids.shape
for k in range(3):
    r0, r1 = k * $ROWS // 3, (k + 1) * $ROWS // 3
    print(f'block {k}/3 -> rows [{r0}, {r1}) ({r1-r0} rows)')
print('HOUT_DRY_MODEL_AND_CALIB_OK:', st.name, text['text_id'])
\"
  "
  avail_gb=$(df -BG "$ROOT" | awk 'NR==2{gsub(/G/,"",$4); print $4}')
  log "info  free disk on $ROOT: ${avail_gb} GiB (need ~130 GiB for merged 40-layer hout + transient work)"
  [ "$avail_gb" -ge 150 ] || { log "FAIL  insufficient disk space (< 150 GiB)"; bad=1; }
  for g in 0 1 2; do
    used=$(nvidia-smi -i "$g" --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | tr -d ' ' || echo "?")
    log "info  GPU $g currently holds ${used} MiB (window mode requires <= $MAX_USED_MIB MiB)"
  done
  log "plan  --window-confirmed: 3 parallel CMP containers (--block 0/3, 1/3, 2/3), rows=$ROWS, sums=$SUMS, experts=grouped_seq, mem-divisor=3 -> CPU --merge -> experts-L<LL>.pt"
  [ "$bad" = 0 ] && log "DRY RUN OK" || log "DRY RUN FAILED"
  exit "$bad"
fi

# ------------------------------------------------------------------ window mode
for g in 0 1 2; do
  used=$(nvidia-smi -i "$g" --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | tr -d ' ' || echo 99999)
  [ "$used" -le "$MAX_USED_MIB" ] || { log "REFUSING: GPU $g holds ${used} MiB (> $MAX_USED_MIB MiB). Stop ds41-live first!"; exit 3; }
done

if [ -s "$HOUT/merged/manifest.json" ]; then
  log "Merged hout already exists at $HOUT/merged/manifest.json; skipping GPU run."
else
  log "Launching 3 parallel fitq.convert.hout shards on CMP GPUs 0, 1, 2 (rows=$ROWS, sums=$SUMS)..."
  PIDS=()
  CPUSETS=("0-15" "16-31" "32-47")
  for g in 0 1 2; do
    bdir="$HOUT/blocks/b${g}"
    wdir="$HOUT/work/b${g}"
    mkdir -p "$bdir" "$wdir"
    docker run --rm --pull never --name "fitq-hout-gpu${g}" \
      --runtime=nvidia --cpuset-cpus "${CPUSETS[$g]}" \
      --shm-size 16g --entrypoint "" \
      --user "$(id -u):$(id -g)" \
      -e NVIDIA_VISIBLE_DEVICES="$g" -e CUDA_VISIBLE_DEVICES=0 \
      -e NVIDIA_DRIVER_CAPABILITIES=compute,utility \
      -e HOME=/tmp -e PYTHONPATH=/fitq \
      -e CUBLAS_WORKSPACE_CONFIG=:4096:8 \
      -e OMP_NUM_THREADS=4 -e OPENBLAS_NUM_THREADS=1 -e MKL_NUM_THREADS=1 \
      -v "$FITQ:/fitq:ro" \
      -v "$MODEL:/model:ro" \
      -v "$CALIB:/calib:ro" \
      -v "$HOUT:/hout" \
      -v /home/mbelli/models:/home/mbelli/models:ro \
      -v /home/mbelli/a4nx-ds41:/home/mbelli/a4nx-ds41:ro \
      -v /home/mbelli/ds41-custom-pack:/home/mbelli/ds41-custom-pack:ro \
      "$IMAGE" python3 -u -m fitq.convert.hout \
        --model /model \
        --text /calib \
        --out "/hout/blocks/b${g}" \
        --work "/hout/work/b${g}" \
        --rows "$ROWS" --seed "$SEED" \
        --block "${g}/3" \
        --experts grouped_seq \
        --sums "$SUMS" \
        --row-chunk off \
        --max-minutes 0 \
        --threads 4 > "$HOUT/logs/block${g}.log" 2>&1 &
    PIDS+=($!)
    log "started fitq-hout-gpu${g} (pid ${PIDS[-1]}, block ${g}/3, cpus ${CPUSETS[$g]})"
  done

  fail=0
  for i in 0 1 2; do
    if wait "${PIDS[$i]}"; then
      log "block ${i}/3 finished OK"
    else
      log "FAIL: block ${i}/3 exited non-zero (see $HOUT/logs/block${i}.log)"
      fail=1
    fi
  done
  [ "$fail" = 0 ] || exit 1

  log "All 3 blocks finished; merging on CPU -> $HOUT/merged ..."
  mkdir -p "$HOUT/merged"
  docker run --rm --network none --entrypoint "" \
    --user "$(id -u):$(id -g)" \
    -e HOME=/tmp -e CUDA_VISIBLE_DEVICES="" -e PYTHONPATH=/fitq \
    -v "$FITQ:/fitq:ro" -v "$MODEL:/model:ro" -v "$CALIB:/calib:ro" -v "$HOUT:/hout" \
    -v /home/mbelli/models:/home/mbelli/models:ro \
    -v /home/mbelli/a4nx-ds41:/home/mbelli/a4nx-ds41:ro \
    -v /home/mbelli/ds41-custom-pack:/home/mbelli/ds41-custom-pack:ro \
    "$IMAGE" python3 -u -m fitq.convert.hout \
      --model /model --text /calib --rows "$ROWS" --seed "$SEED" \
      --merge /hout/blocks/b0 /hout/blocks/b1 /hout/blocks/b2 \
      --out /hout/merged --merge-procs 4 2>&1 | tee -a "$LOG"
fi

# Extract compact experts-only files (~1.3 GiB vs ~2.8 GiB) for pilot layers (and any requested layers)
mkdir -p "$HOUT/experts"
log "Extracting lightweight experts-only H_out files for pilot layers (22,27,36,37,38,39)..."
docker run --rm --network none --entrypoint "" \
  --user "$(id -u):$(id -g)" \
  -e HOME=/tmp -e CUDA_VISIBLE_DEVICES="" \
  -v "$HOUT:/hout" \
  "$IMAGE" python3 -u -c "
import os, torch
for L in (22, 27, 36, 37, 38, 39):
    src = f'/hout/merged/layer{L:03d}.pt'
    dst = f'/hout/experts/experts-L{L:02d}.pt'
    if os.path.exists(dst):
        print(f'exists {dst}', flush=True)
        continue
    d = torch.load(src, map_location='cpu', weights_only=False)
    ex = d['experts']
    tmp = dst + '.tmp'
    torch.save(ex, tmp)
    os.replace(tmp, dst)
    mb = os.path.getsize(dst) / (1024**2)
    print(f'extracted {dst}: {mb:.1f} MiB, ntok={ex[\"ntok\"]}, min_n={int(ex[\"n\"].min())}', flush=True)
" 2>&1 | tee -a "$LOG"
log "HOUT COMPLETE: $HOUT/merged + $HOUT/experts"
