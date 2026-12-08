#!/usr/bin/env bash
# Launch DeepSeek-V4.1-Flash-1017 (FITQ 1.0 SyAv / legacy A4NX, 0 mul1) in TP3 on 3x 80 GB CMP 170HX.
# Prefer ./start.sh, which builds the image if needed and waits for /health.
set -euo pipefail
cd "$(dirname "$0")"
ENV_FILE=${ENV_FILE:-.env}
[ -f "$ENV_FILE" ] && set -a && . "$ENV_FILE" && set +a

IMAGE=${IMAGE:-ds41-flash-3x80gb:latest}
NAME=${NAME:-ds41-flash-3x80gb}
MODELS_DIR=${MODELS_DIR:?set MODELS_DIR in .env}
BIND=${BIND:-127.0.0.1}
PORT=${PORT:-8000}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-524288}
MAX_NUM_SEQS=${MAX_NUM_SEQS:-4}
GPU_MEMORY_UTILIZATION=${GPU_MEMORY_UTILIZATION:-0.97}
P2P=${P2P:-1}
CACHE_DIR=${CACHE_DIR:-$PWD/cache}
SPEC_TOKENS=${SPEC_TOKENS:-5}
DRY_RUN=${DRY_RUN:-0}

MODEL=/models/DeepSeek-V4.1-Flash-1017-hybrid
ENGRAM=/models/DeepSeek-V4.1-Flash-1017-engram
for d in DeepSeek-V4.1-Flash-1017-hybrid DeepSeek-V4.1-Flash-1017-engram; do
  [ -d "$MODELS_DIR/$d" ] || { echo "missing $MODELS_DIR/$d (run ./tools/download.sh)"; exit 1; }
done

if [ "$DRY_RUN" != 1 ]; then
  if docker ps --format '{{.Names}}' | grep -qx "$NAME"; then docker stop -t 120 "$NAME" > /dev/null; fi
  docker rm "$NAME" > /dev/null 2>&1 || true
  if [ -n "${GPUS:-}" ]; then
    used=$(nvidia-smi -i "$GPUS" --query-gpu=memory.used --format=csv,noheader,nounits | paste -sd+ | bc)
  else
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | paste -sd+ | bc)
  fi
  [ "${used:-0}" -gt 2000 ] && { echo "GPUs are busy ($used MiB in use): stop other GPU workloads first"; exit 1; }
fi

if [ -n "${GPUS:-}" ]; then GPU_ARG=(--gpus "device=$GPUS"); else GPU_ARG=(--gpus all); fi
if [ "$P2P" = 1 ]; then P2P_ENV=(-e NCCL_P2P_LEVEL=SYS); else P2P_ENV=(-e NCCL_P2P_DISABLE=1 -e NCCL_IGNORE_DISABLED_P2P=1); fi
[ "$DRY_RUN" = 1 ] || mkdir -p "$CACHE_DIR/root-cache" "$CACHE_DIR/triton" "$CACHE_DIR/tilelang"

NUMA=()
if [ "${NUMA_BIND:-0}" = 1 ] && [ "$(ls -d /sys/devices/system/node/node[0-9]* 2>/dev/null | wc -l)" -gt 1 ]; then
  NUMA=(--numa-bind)
fi

: "${DSV41_VARIANTS=dsv41_topk_meta,dsv41_h2d_lean,dsv41_ragged_lean,dsv41_gate,dsv41_ce_ring,dsv41_split_reduce,dsv41_engram_prefetch,dsv41_mhc_pcfg,dsv41_prefill_pack,dsv41_attn_slices}"
: "${DSV41_DYNK=accept:3,5}"
: "${DSV41_MXFP4_DET=1}"
: "${DSV41_MXFP4_FAST_DECODE=1}"
: "${VLLM_DSV41_OFFLOAD_VISION_EMBED=1}"
: "${DSV41_TP3_IPC=1}"
: "${DSV41_CE3=1}"
: "${DSV41_CE_MEDIUM=1}"
: "${DSV41_SPLIT_MIN_ROWS=256}"
: "${DSV41_ATTN_SLICES_PURE_PREFILL=1}"
: "${DSV41_TOPK_META_MAX=24}"
: "${DSV41_WO_A_MAX_M=24}"
: "${DSV41_FP8W_DUAL_BYTES=2097152}"
: "${DSV41_FAIR=1}"
: "${DSV41_FAIR_DECODE_SHARE=0.5}"
: "${DSV41_FAIR_CHUNK=256}"
: "${DSV41_FAIR_MAX_DECODE_STEPS=128}"

GRAPHS=${TP3_GRAPHS:-'{"cudagraph_mode": "FULL_AND_PIECEWISE", "cudagraph_capture_sizes": [1,2,3,4,5,6,8,12,16,18,20,24]}'}

COMMON_ENV=(
  -e VLLM_PLUGINS=vllm_exl3 -e VLLM_ENGINE_READY_TIMEOUT_S=3600 -e VLLM_EXL3_MODEL_DIR="$MODEL"
  -e VLLM_USE_V2_MODEL_RUNNER=0 -e DSV41_DSPARK_V1=1 -e VLLM_EXL3_COOP=1
  -e VLLM_EXL3_TC_PREFILL_ROWS="${VLLM_EXL3_TC_PREFILL_ROWS:-2048}"
  -e VLLM_EXL3_TC_MOE_SO=/opt/dsv41-tc-moe/_dsv41_tc_moe_C.abi3.so
  -e VLLM_EXL3_TC_HOOK=/opt/dsv41-tc-moe/exl3_tc_hook.py
  -e VLLM_EXL3_MOE_TP_ALIGN=128 -e VLLM_EXL3_MOE_TP_ROTATE=1
  -e NCCL_CUMEM_ENABLE=0 -e NCCL_CUMEM_HOST_ENABLE=0 "${P2P_ENV[@]}"
  -e DSV41_ENGRAM_STORAGE=ssd -e DSV41_ENGRAM_DIR="$ENGRAM"
  -e DSV41_EXPERTS_ONLY_FILES_RE='^(a4nx|fitq)-L[0-9]+\.safetensors$'
  -e TORCH_CUDA_ARCH_LIST=8.0 -e TORCHINDUCTOR_CACHE_DIR=/root/.cache/inductor
  -e VLLM_DSV41_DECODE_SPLITK=1 -e DSV41_SHARED_HEAVY_BLOCKS=1 -e DSV41_DRAFT_HEAD_FP8=1
  -e DSV41_PREFILL_CHUNK_REQS=1 -e DSV41_INDEXER_BUF_MULT=4
  -e VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=1 -e DSV41_TP3_IPC="$DSV41_TP3_IPC"
  -e DSV41_TC768="${TP3_TC:-0}" -e VLLM_EXL3_TC_MOE_V2="${TP3_TC_V2:-0}" -e VLLM_EXL3_TC_MOE_PREFILL="${TP3_TC:-0}"
  -e DSV41_CE3="$DSV41_CE3" -e DSV41_DECODE_BLOCK_H="${DSV41_DECODE_BLOCK_H:-16}"
  -e FLASHINFER_WORKSPACE_BASE=/root/.cache/fi-tp3
  -e DSV41_TP_PAD_GROUPS=9 -e CUDA_DEVICE_ORDER=PCI_BUS_ID
)

OPT_ENV=()
for v in DSV41_VARIANTS DSV41_GATE_TAU DSV41_DYNK DSV41_DYNK_FILE DSV41_LOADFAST DSV41_LOADFAST_CHECKSUM \
         DSV41_MXFP4_DET DSV41_FAIR DSV41_FAIR_DECODE_SHARE DSV41_FAIR_CHUNK DSV41_FAIR_MAX_DECODE_STEPS \
         DSV41_SPLIT_MIN_ROWS DSV41_SPLIT_CUTS DSV41_CE_MEDIUM DSV41_CE_MEDIUM_MIN_BYTES \
         DSV41_ATTN_SLICES_PURE_PREFILL DSV41_TOPK_META_MAX DSV41_WO_A_MAX_M DSV41_FP8W_DUAL_BYTES \
         VLLM_DSV41_OFFLOAD_VISION_EMBED VLLM_DSV41_IN_GRAPH_TEXT_EMBED \
         DSV41_MXFP4_FAST_DECODE DSV41_MXFP4_FAST_DECODE_MAX_M DSV41_MXFP4_FAST_DECODE_DQ \
         DSV41_AR3_VARIANTS A4NX_ACT; do
  if [ -n "${!v+x}" ]; then OPT_ENV+=(-e "$v=${!v}"); fi
done

XM=(); for m in ${EXTRA_RO_MOUNTS:-}; do XM+=(-v "$m:$m:ro"); done

RUN=(docker run -d --name "$NAME" "${GPU_ARG[@]}" --ipc=host --cap-add SYS_NICE
  --ulimit memlock=-1 --ulimit stack=67108864
  -v "$MODELS_DIR:/models:ro" "${XM[@]}"
  -v "$CACHE_DIR/root-cache:/root/.cache" -v "$CACHE_DIR/triton:/root/.triton" -v "$CACHE_DIR/tilelang:/root/.tilelang"
  -p "$BIND:$PORT:$PORT"
  "${COMMON_ENV[@]}" "${OPT_ENV[@]}"
  --entrypoint vllm "$IMAGE" serve "$MODEL"
  --quantization exl3 --load-format safetensors --safetensors-load-strategy lazy
  --tensor-parallel-size 3 --pipeline-parallel-size 1
  --served-model-name deepseek-v4.1-flash
  --host 0.0.0.0 --port "$PORT"
  --max-model-len "$MAX_MODEL_LEN" --max-num-seqs "$MAX_NUM_SEQS" --max-num-batched-tokens 2048
  --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION"
  --kv-cache-dtype fp8_ds_mla --enable-prefix-caching
  --compilation-config "$GRAPHS" --async-scheduling
  --speculative-config "{\"method\": \"dspark\", \"num_speculative_tokens\": $SPEC_TOKENS}"
  --tokenizer-mode deepseek_v41
  --enable-auto-tool-choice --tool-call-parser deepseek_v41 --reasoning-parser deepseek_v41
  "${NUMA[@]}"
  ${EXTRA_ARGS:-})

if [ "$DRY_RUN" = 1 ]; then printf '%q ' "${RUN[@]}"; echo; exit 0; fi
"${RUN[@]}" > /dev/null
echo "started $NAME (tp3) on $BIND:$PORT; logs: docker logs -f $NAME"
