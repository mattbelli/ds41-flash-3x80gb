#!/usr/bin/env bash
# worker_cmp_fitq.sh <gpu_idx> [cpuset]
# Claims unclaimed layers from queue_pilot6.txt via flock, encodes with official FITQ 1.0 SyAv
# two-sided encoder on CMP 170HX (sm_80, prebuilt fitq-cache .so, 82C thermal guard), verifies
# CHECK.json, and assembles shards/L<LL>-fitq-<tag>.safetensors.
set -euo pipefail

GPU=${1:?usage: worker_cmp_fitq.sh <gpu_idx> [cpuset]}
CPUS=${2:-$((GPU*16))-$((GPU*16+15))}
ROOT=/home/mbelli/cmp-llm-lab/fitq-pilot
FITQ=/home/mbelli/cmp-llm-lab/fitq-upstream
QUEUE=${QUEUE:-$ROOT/queue_pilot6.txt}
IMAGE=${IMAGE:-ds41-cmp170hx:tp3-opt4-fitq1}
CAP_HO=/home/mbelli/a4nx-ds41/capture/runs/20261124T230143-window/cap
LOG="$ROOT/logs/cmp-gpu${GPU}.log"
mkdir -p "$ROOT/logs" "$ROOT/claims" "$ROOT/blocks" "$ROOT/shards"

log() { echo "[$(date -u +%H:%M:%S) cmp-gpu${GPU}] $*" | tee -a "$LOG"; }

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
    echo "cmp-gpu${GPU} pid=$$ $(date -u +%FT%TZ)" > "$CLAIM"
    chosen="$L $CGU $CDN $TAG"
    break
  done < "$QUEUE"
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

log "worker starting on A100 GPU $GPU (cpus=$CPUS, queue=$QUEUE)"
while [ ! -e "$ROOT/STOP" ]; do
  temp=$(nvidia-smi -i "$GPU" --query-gpu=temperature.gpu --format=csv,noheader,nounits 2>/dev/null | tr -d ' ' || echo 0)
  if [ "${temp:-0}" -ge 82 ]; then
    log "TEMP GUARD: GPU $GPU at ${temp}C >= 82C; sleeping 60s"
    sleep 60
    continue
  fi
  item=$(claim_next)
  if [ -z "$item" ]; then
    log "queue empty; exiting cleanly"
    break
  fi
  read -r L CGU CDN TAG <<< "$item"
  LL=$(printf %02d "$L")
  CLAIM="$ROOT/claims/L${LL}-fitq-${TAG}.claim"
  SRC=$(src_of "$L")
  BDIR="$ROOT/blocks/L${LL}-fitq-${TAG}"
  SHARD="$ROOT/shards/L${LL}-fitq-${TAG}.safetensors"
  HOUT_EX="$ROOT/hout/experts/experts-L${LL}.pt"
  [ -s "$HOUT_EX" ] || HOUT_EX="$ROOT/hout/merged/layer$(printf %03d "$L").pt"
  mkdir -p "$BDIR"

  SRC_IN=$(echo "$SRC" | sed 's|^/home/mbelli/a4nx-ds41|/a4nx|; s|^/home/mbelli/ds41-custom-pack|/cpack|')
  HOUT_IN=$(echo "$HOUT_EX" | sed "s|^$ROOT|/pilot|")
  HO_ARG=""
  [ -s "$CAP_HO/X_L${LL}_ho.npy" ] && HO_ARG="--ho-x /a4nx/capture/runs/20261124T230143-window/cap/X_L${LL}_ho.npy"
  GU_ONLY=0
  GU_ARG=""
  SKIP_HO_ARG="${SKIP_HO_EVAL:+--skip-ho-eval}"
  if can_reuse_down "$L" "$CGU" "$CDN"; then
    GU_ONLY=1
    GU_ARG="--gate-up-only"
    SKIP_HO_ARG="--skip-ho-eval"
  fi

  log "CLAIMED L${LL}-fitq-${TAG} (src=$(basename "$SRC"), gate_up_only=$GU_ONLY, existing=$(ls "$BDIR"/e*.json 2>/dev/null | wc -l)/24)"

  if ! docker run --rm --pull never --name "fitq-enc-cmp${GPU}" \
    --runtime=nvidia --cpuset-cpus "$CPUS" --entrypoint "" \
    --user "$(id -u):$(id -g)" \
    -e NVIDIA_VISIBLE_DEVICES="$GPU" -e CUDA_VISIBLE_DEVICES=0 \
    -e NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    -e HOME=/tmp -e FITQ_ROOT=/fitq -e FITQ_CACHE_DIR=/pilot/fitq-cache/gpu${GPU} \
    -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    -e OMP_NUM_THREADS=4 -e OPENBLAS_NUM_THREADS=1 -e MKL_NUM_THREADS=1 \
    -v "$ROOT:/pilot" \
    -v "$FITQ:/fitq:ro" \
    -v /home/mbelli/a4nx-ds41:/a4nx:ro \
    -v /home/mbelli/ds41-custom-pack:/cpack:ro \
    "$IMAGE" python3 -u /pilot/encode_fitq_layer.py \
      --src "$SRC_IN" \
      --layer "$L" \
      --hin-dir "/pilot/hin/L${LL}" \
      --hout "$HOUT_IN" \
      --out "/pilot/blocks/L${LL}-fitq-${TAG}" \
      --code "$CGU" --code-down "$CDN" \
      --effort "${EFFORT_GU:-1x}" --effort-down "${EFFORT_DN:-1x}" \
      --expert-chunk 16 \
      $HO_ARG $SKIP_HO_ARG $GU_ARG >> "$LOG" 2>&1; then
    log "ERROR encoding L${LL}-fitq-${TAG} (releasing claim)"
    rm -f "$CLAIM"
    sleep 10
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
    python3 -c "from pathlib import Path; [p.unlink() for p in Path('$BDIR').glob('e*-*.safetensors')]"
    rm -f "$CLAIM"
    log "DONE L${LL}-fitq-${TAG}: CHECK PASS + assembled $(basename "$SHARD")"
  else
    log "CHECK FAIL on L${LL}-fitq-${TAG} (keeping claim for inspection!)"
  fi
done
log "worker exiting"
