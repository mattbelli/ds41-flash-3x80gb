#!/usr/bin/env bash
# worker_v100_fitq.sh <v100_gpu_idx>
# Runs on serv: claims unclaimed layers from the END of queue_pilot6.txt via flock,
# rsyncs mxfp4 + hin/L<LL> + compact experts-L<LL>.pt (~1.3 GiB) + X_L<LL>_ho.npy to v100,
# encodes via a4nx-v100:enc (sm_70 prebuilt .so in ~/fitq-pilot/fitq-cache/gpu<N>, --expert-chunk 16,
# 82C temp guard via gpujob.py), pulls blocks back, verifies CHECK.json, assembles shard,
# and prunes temporary inputs on v100.
set -euo pipefail

GPU=${1:?usage: worker_v100_fitq.sh <0|1>}
MEM="12g"
ROOT=/home/mbelli/cmp-llm-lab/fitq-pilot
QUEUE=${QUEUE:-$ROOT/queue_pilot6.txt}
CAP_HO=/home/mbelli/a4nx-ds41/capture/runs/20261124T230143-window/cap
LOG="$ROOT/logs/v100-gpu${GPU}.log"
mkdir -p "$ROOT/logs" "$ROOT/claims" "$ROOT/blocks" "$ROOT/shards"

log() { echo "[$(date -u +%H:%M:%S) v100-gpu${GPU}] $*" | tee -a "$LOG"; }

src_of() {
  local L=$1
  local f1="/home/mbelli/a4nx-ds41/data/mxfp4-repack/model-$(printf %05d $((L + 1)))-of-00040.safetensors"
  local f2="/home/mbelli/ds41-custom-pack/mxfp4/model-$(printf %05d $((L + 1)))-of-00040.safetensors"
  [ -s "$f1" ] && echo "$f1" || echo "$f2"
}

claim_next() {
  exec 9>"$ROOT/claims/.lock"
  flock -x 9
  local chosen=""
  while read -r L CGU CDN; do
    [ -z "${L:-}" ] && continue
    local LL TAG SHARD CLAIM
    LL=$(printf %02d "$L")
    if [ "$CGU" = "$CDN" ]; then TAG="$CGU"; else TAG="${CGU}d${CDN}"; fi
    SHARD="$ROOT/shards/L${LL}-fitq-${TAG}.safetensors"
    CLAIM="$ROOT/claims/L${LL}-fitq-${TAG}.claim"
    [ -s "$SHARD" ] && [ -s "$ROOT/blocks/L${LL}-fitq-${TAG}/CHECK.json" ] && continue
    [ -e "$CLAIM" ] && continue
    echo "v100-gpu${GPU} pid=$$ $(date -u +%FT%TZ)" > "$CLAIM"
    chosen="$L $CGU $CDN $TAG"
    break
  done < <(tac "$QUEUE")
  flock -u 9
  exec 9>&-
  echo "$chosen"
}

can_reuse_down() {
  local L=$1 CGU=$2 CDN=$3
  local LL=$(printf %02d "$L")
  if [ "$CGU" = "t3" ] && [ "$CDN" = "t3" ] \
     && [ -s "$ROOT/shards/L${LL}-fitq-t2p5dt3.safetensors" ] \
     && [ -s "$ROOT/blocks/L${LL}-fitq-t2p5dt3/CHECK.json" ]; then
    python3 -c "import json,sys; d=json.load(open('$ROOT/blocks/L${LL}-fitq-t2p5dt3/CHECK.json')); sys.exit(0 if d.get('verdict')=='PASS' and d.get('code_down')=='t3' else 1)"
    return $?
  fi
  return 1
}

log "v100 worker starting on v100 GPU $GPU (mem=$MEM, queue=$QUEUE)"
ssh -o BatchMode=yes v100 "mkdir -p ~/fitq-pilot/data/mxfp4 ~/fitq-pilot/data/hin ~/fitq-pilot/data/hout ~/fitq-pilot/data/ho ~/fitq-pilot/blocks ~/fitq-pilot/runs"
rsync -a "$ROOT/encode_fitq_layer.py" "v100:fitq-pilot/encode_fitq_layer.py"

while [ ! -e "$ROOT/STOP" ]; do
  item=$(claim_next)
  if [ -z "$item" ]; then
    log "queue empty; exiting cleanly"
    break
  fi
  read -r L CGU CDN TAG <<< "$item"
  LL=$(printf %02d "$L")
  CLAIM="$ROOT/claims/L${LL}-fitq-${TAG}.claim"
  SRC=$(src_of "$L")
  SRC_BASE="model-$(printf %05d $((L + 1)))-of-00040.safetensors"
  HOUT_EX="$ROOT/hout/experts/experts-L${LL}.pt"
  BDIR="$ROOT/blocks/L${LL}-fitq-${TAG}"
  SHARD="$ROOT/shards/L${LL}-fitq-${TAG}.safetensors"
  mkdir -p "$BDIR"

  if [ ! -s "$HOUT_EX" ]; then
    log "ERROR: compact experts H_out missing: $HOUT_EX (run run_hout_3cmp.sh first!)"
    rm -f "$CLAIM"
    exit 1
  fi

  log "CLAIMED L${LL}-fitq-${TAG}; syncing mxfp4 + hin + experts-hout to v100..."
  HO_ARG=""
  if ! (rsync -a "$SRC" "v100:fitq-pilot/data/mxfp4/$SRC_BASE" && \
        rsync -a "$ROOT/hin/L${LL}/" "v100:fitq-pilot/data/hin/L${LL}/" && \
        rsync -a "$HOUT_EX" "v100:fitq-pilot/data/hout/experts-L${LL}.pt"); then
    log "ERROR rsyncing inputs for L${LL}-fitq-${TAG} (releasing claim)"
    rm -f "$CLAIM"
    sleep 30
    continue
  fi
  if [ -s "$CAP_HO/X_L${LL}_ho.npy" ]; then
    rsync -a "$CAP_HO/X_L${LL}_ho.npy" "v100:fitq-pilot/data/ho/X_L${LL}_ho.npy" && HO_ARG="--ho-x /fp/data/ho/X_L${LL}_ho.npy" || true
  fi

  if ls "$BDIR"/e*.json >/dev/null 2>&1; then
    rsync -a "$BDIR/" "v100:fitq-pilot/blocks/L${LL}-fitq-${TAG}/" || true
  fi

  NAME="fitq-gpu${GPU}-L${LL}"
  CHUNK="${EXPERT_CHUNK:-16}"
  GU_ONLY=0
  GU_ARG=""
  SKIP_HO_ARG="${SKIP_HO_EVAL:+--skip-ho-eval}"
  if can_reuse_down "$L" "$CGU" "$CDN"; then
    GU_ONLY=1
    GU_ARG="--gate-up-only"
    SKIP_HO_ARG="--skip-ho-eval"
  fi
  log "Launching a4nx-v100:enc for L${LL}-fitq-${TAG} on v100 GPU $GPU (sm_70, --expert-chunk $CHUNK, gate_up_only=$GU_ONLY)..."

  if ! ssh -o BatchMode=yes v100 "
    set -euo pipefail
    mkdir -p \$HOME/fitq-pilot/runs/$NAME \$HOME/fitq-pilot/blocks/L${LL}-fitq-${TAG}
    docker rm -f '$NAME' >/dev/null 2>&1 || true
    docker run --rm --name '$NAME' --gpus '\"device=$GPU\"' --user \"\$(id -u):\$(id -g)\" \
      --memory $MEM --shm-size 2g \
      -e HOME=/tmp -e FITQ_ROOT=/fp/fitq-upstream -e FITQ_CACHE_DIR=/fp/fitq-cache/gpu${GPU} \
      -e TORCH_CUDA_ARCH_LIST=7.0 -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      -v \"\$HOME/fitq-pilot:/fp\" \
      -v \"\$HOME/a4nx-ds41/v100:/v100util:ro\" \
      a4nx-v100:enc \
      python3 /v100util/gpujob.py --tag '$NAME' --dir '/fp/runs/$NAME' -- \
      python3 -u /fp/encode_fitq_layer.py \
        --src '/fp/data/mxfp4/$SRC_BASE' \
        --layer $L \
        --hin-dir '/fp/data/hin/L${LL}' \
        --hout '/fp/data/hout/experts-L${LL}.pt' \
        --out '/fp/blocks/L${LL}-fitq-${TAG}' \
        --code '$CGU' --code-down '$CDN' \
        --effort '${EFFORT_GU:-1x}' --effort-down '${EFFORT_DN:-1x}' \
        --expert-chunk $CHUNK \
        $HO_ARG $SKIP_HO_ARG $GU_ARG
  " >> "$LOG" 2>&1; then
    log "ERROR encoding L${LL}-fitq-${TAG} on v100 GPU $GPU (pulling partial blocks & releasing claim)"
    rsync -a "v100:fitq-pilot/blocks/L${LL}-fitq-${TAG}/" "$BDIR/" 2>/dev/null || true
    rm -f "$CLAIM"
    sleep 30
    continue
  fi

  log "Finished encode L${LL}-fitq-${TAG} on v100; pulling blocks back to serv..."
  if ! rsync -a "v100:fitq-pilot/blocks/L${LL}-fitq-${TAG}/" "$BDIR/"; then
    log "ERROR pulling blocks for L${LL}-fitq-${TAG} (keeping claim)"
    continue
  fi

  A4_TAG="3.0"
  [ "$CGU" = "t2p5" ] && [ "$CDN" = "t3" ] && A4_TAG="2.5d3.0"
  [ "$CGU" = "t2p5" ] && [ "$CDN" = "t2p5" ] && A4_TAG="2.5"
  REF_CHK="/home/mbelli/ds41-opt4/blocks/L${LL}-${A4_TAG}/CHECK.json"
  REF_ARG=""
  [ -s "$REF_CHK" ] && REF_ARG="--ref-a4nx-check $REF_CHK"
  REUSE_CHK=""
  REUSE_ASM=""
  if [ "$GU_ONLY" = "1" ]; then
    REUSE_CHK="--reuse-down-blocks $ROOT/blocks/L${LL}-fitq-t2p5dt3"
    REUSE_ASM="--reuse-down $ROOT/shards/L${LL}-fitq-t2p5dt3.safetensors"
  fi
  if python3 "$ROOT/check_fitq_layer.py" --blocks "$BDIR" $REF_ARG $REUSE_CHK --write >> "$LOG" 2>&1; then
    python3 "$ROOT/assemble_fitq_layer.py" \
      --layer "$L" --code "$CGU" --code-down "$CDN" \
      --blocks "$BDIR" $REUSE_ASM --out "$SHARD" >> "$LOG" 2>&1
    # Prune redundant local block safetensors (keep e*-*.json + CHECK.json)
    python3 -c "from pathlib import Path; [p.unlink() for p in Path('$BDIR').glob('e*-*.safetensors')]"
    rm -f "$CLAIM"
    log "DONE L${LL}-fitq-${TAG}: CHECK PASS + assembled $(basename "$SHARD"); pruning v100 temp files"
    ssh -o BatchMode=yes v100 "python3 -c \"
import pathlib, shutil
for p in [
    pathlib.Path.home() / 'fitq-pilot/data/mxfp4/$SRC_BASE',
    pathlib.Path.home() / 'fitq-pilot/data/hout/experts-L${LL}.pt',
    pathlib.Path.home() / 'fitq-pilot/data/ho/X_L${LL}_ho.npy',
]:
    if p.exists(): p.unlink()
for d in [
    pathlib.Path.home() / 'fitq-pilot/data/hin/L${LL}',
    pathlib.Path.home() / 'fitq-pilot/blocks/L${LL}-fitq-${TAG}',
]:
    if d.exists(): shutil.rmtree(d)
\"" || true
  else
    log "CHECK FAIL on L${LL}-fitq-${TAG} (keeping claim for inspection!)"
  fi
done
log "v100 worker exiting"
