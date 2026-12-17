#!/usr/bin/env bash
# Launch DeepSeek-V4.1-Flash (v5 V2 engine: standalone FITQ 1.0, 0 mul1) in TP3 on 3x 80 GB sm_80.
# Prefer ./start.sh, which builds the image if needed and waits for /health.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

# Save caller overrides before sourcing .env so CLI overrides (e.g. DRY_RUN=1 P2P=0) always win.
_CALLER_DRY_RUN="${DRY_RUN:-}"
_CALLER_IMAGE="${IMAGE:-}"
_CALLER_NAME="${NAME:-}"
_CALLER_BIND="${BIND:-}"
_CALLER_PORT="${PORT:-}"
_CALLER_MODELS_DIR="${MODELS_DIR:-}"
_CALLER_GPUS="${GPUS:-}"
_CALLER_P2P="${P2P:-}"
_CALLER_KV_OFFLOAD_GB="${KV_OFFLOAD_GB:-}"
_CALLER_GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-}"
_CALLER_NCCL_P2P_LEVEL="${NCCL_P2P_LEVEL:-}"

ENV_FILE="${ENV_FILE:-.env}"
[ -f "$ENV_FILE" ] && set -a && . "$ENV_FILE" && set +a

DRY_RUN="${_CALLER_DRY_RUN:-${DRY_RUN:-0}}"
IMAGE="${_CALLER_IMAGE:-${IMAGE:-ds41-flash-3x80gb:latest}}"
NAME="${_CALLER_NAME:-${NAME:-ds41-flash-3x80gb}}"
BIND="${_CALLER_BIND:-${BIND:-127.0.0.1}}"
PORT="${_CALLER_PORT:-${PORT:-8000}}"
MODELS_DIR="${_CALLER_MODELS_DIR:-${MODELS_DIR:?set MODELS_DIR in .env}}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-deepseek-v4.1-flash}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-524288}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-4}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-2048}"
GPU_MEMORY_UTILIZATION="${_CALLER_GPU_MEMORY_UTILIZATION:-${GPU_MEMORY_UTILIZATION:-0.968}}"
KV_CACHE_DTYPE="${KV_CACHE_DTYPE:-auto}"
KV_OFFLOAD_GB="${_CALLER_KV_OFFLOAD_GB:-${KV_OFFLOAD_GB:-0}}"
KV_OFFLOADING_BACKEND="${KV_OFFLOADING_BACKEND:-native}"
P2P="${_CALLER_P2P:-${P2P:-1}}"
NCCL_P2P_LEVEL="${_CALLER_NCCL_P2P_LEVEL:-${NCCL_P2P_LEVEL:-PHB}}"
GPUS="${_CALLER_GPUS:-${GPUS:-}}"
CACHE_DIR="${CACHE_DIR:-$ROOT/cache}"
SPEC_TOKENS="${SPEC_TOKENS:-5}"

MODEL=/models/DeepSeek-V4.1-Flash-1017-hybrid
ENGRAM=/models/DeepSeek-V4.1-Flash-1017-engram
for d in DeepSeek-V4.1-Flash-1017-hybrid DeepSeek-V4.1-Flash-1017-engram; do
  [ -d "$MODELS_DIR/$d" ] || { echo "missing $MODELS_DIR/$d (run ./tools/download.sh)" >&2; exit 1; }
done

if [ "$DRY_RUN" != "1" ]; then
  if docker ps --format '{{.Names}}' | grep -qx "$NAME"; then
    docker stop -t 120 "$NAME" >/dev/null
  fi
  docker rm "$NAME" >/dev/null 2>&1 || true
  if [ -n "$GPUS" ]; then
    used=$(nvidia-smi -i "$GPUS" --query-gpu=memory.used --format=csv,noheader,nounits | paste -sd+ | bc)
  else
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | paste -sd+ | bc)
  fi
  if [ "${used:-0}" -gt 2000 ]; then
    echo "GPUs are busy (${used} MiB in use): stop other GPU workloads first" >&2
    exit 1
  fi
  mkdir -p "$CACHE_DIR/root-cache" "$CACHE_DIR/triton" "$CACHE_DIR/tilelang"
fi

if [ -n "$GPUS" ]; then
  GPU_ARG=(--gpus "device=$GPUS")
else
  GPU_ARG=(--gpus all)
fi

ENV_ARGS=(
  -e CUDA_DEVICE_ORDER=PCI_BUS_ID
  -e TORCH_CUDA_ARCH_LIST=8.0
  -e TORCHINDUCTOR_CACHE_DIR=/root/.cache/inductor
  -e VLLM_ENGINE_READY_TIMEOUT_S="${VLLM_ENGINE_READY_TIMEOUT_S:-3600}"
  -e NCCL_CUMEM_ENABLE=0
  -e NCCL_CUMEM_HOST_ENABLE=0
)

if [ "$P2P" = "1" ]; then
  ENV_ARGS+=(
    -e NCCL_P2P_LEVEL="$NCCL_P2P_LEVEL"
    -e VLLM_CUSTOM_ALLREDUCE_PCIE_P2P="${VLLM_CUSTOM_ALLREDUCE_PCIE_P2P:-1}"
    -e VLLM_CUSTOM_ALLREDUCE_PCIE_P2P_SAME_NUMA="${VLLM_CUSTOM_ALLREDUCE_PCIE_P2P_SAME_NUMA:-1}"
  )
else
  ENV_ARGS+=(
    -e NCCL_P2P_DISABLE=1
    -e NCCL_IGNORE_DISABLED_P2P=1
    -e VLLM_CUSTOM_ALLREDUCE_PCIE_P2P=0
  )
fi

# V2 engine + sm80 plugin + hybrid FITQ/MXFP4 + TP3 defaults (all overridable via .env or env).
: "${VLLM_USE_V2_MODEL_RUNNER=1}"
: "${VLLM_EXL3_HYBRID=1}"
: "${VLLM_EXL3_FAST_LOAD=1}"
: "${VLLM_EXL3_EXPERTS_CONTIGUOUS=1}"

# Pillar 1: Standalone FITQ 1.0 (t2..t6, rot_in 128..1024, ABI v2) INT8/Hadamard routed experts
: "${FITQ_ACT=i8}"
: "${FITQ_DECODE_MAX_ROWS=64}"
: "${FITQ_PREFILL_ROWS=2048}"
: "${FITQ_DEDUP_SUH=1}"

# Pillar 2: TP3 head/group + vocab padding + 3-rank P2P all-reduce + Gen4-calibrated DSpark adaptive depth
: "${DSV41_TP_PAD_GROUPS=9}"
: "${DSV41_VOCAB_PAD=1}"
: "${VLLM_SM80_ALLREDUCE=1}"
: "${VLLM_SM80_ALLREDUCE_ROUND_ONCE=1}"
: "${VLLM_SM80_FLAGS_TP3_KPAIR=1}"
: "${VLLM_SM80_FLAGS_TP3_SLOW_RANK=0}"
: "${VLLM_SM80_FLAGS_TP3_RING=1}"
: "${VLLM_SM80_FLAGS_TP3_RING_BF16_WO_B=1}"
: "${VLLM_SM80_PREFILL_REDUCE_OVERLAP=1}"
: "${VLLM_SM80_SHARD_ARGMAX=1}"
VLLM_SM80_TUNING_FILE="${VLLM_SM80_TUNING_FILE-/opt/vllm-ampere-next/profiles/a100-tp3-serv-tuning.toml}"
VLLM_DSPARK_ADAPTIVE_DEPTH="${VLLM_DSPARK_ADAPTIVE_DEPTH-/opt/vllm-ampere-next/profiles/a100-tp3-dspark-depth-policy.json}"

# Pillar 3: Deterministic MXFP4 Marlin + fast deterministic MXFP4 decode + 1.004 B/param FP8 GEMV dense
: "${DSV41_MXFP4_DET=1}"
: "${DSV41_DET_ALIGN=1}"
: "${DSV41_MXFP4_FAST_DECODE=1}"
: "${DSV41_MXFP4_FAST_DECODE_MAX_M=32}"
: "${DSV41_MXFP4_FAST_DECODE_DQ=2}"
: "${VLLM_DSV41_MXFP8_LINEAR_MODE=fp8_gemv}"
: "${DSV41_FP8_GEMV_MAX_M=24}"
: "${DSV41_FP8_GEMV_SCRATCH_MB=32}"
: "${DSV41_FP8W_DUAL_BYTES=0}"
: "${DSV41_FP8W_DUAL_MAX_M=0}"
: "${VLLM_DEEPSEEK_V41_WO_A_GROUPED_GEMM=1}"
: "${VLLM_DEEPSEEK_V41_FAST_WO_A=1}"

# Pillar 4: Vision + Aligner pinned host offload (reclaims 0.904 GiB/card)
: "${VLLM_DSV41_OFFLOAD_VISION_EMBED=1}"

# Pillar 5: Fair prefill/decode chunking (V2 + OffloadingConnector compatible)
: "${DSV41_FAIR=1}"
: "${DSV41_FAIR_CHUNK=1024}"
: "${DSV41_FAIR_MAX_PARTIAL_PREFILLS=2}"
: "${VLLM_FAIR_PREFILL_SHORT_BYPASS=1}"

# sm_80 DS4.1 fused attention, fast FP32 mHC, fast BF16 split-K router, early Engram, and SSD tables
: "${VLLM_DEEPSEEK_V41_FUSED_MHC=1}"
: "${VLLM_DEEPSEEK_V41_FUSED_MHC_FINISH=1}"
: "${VLLM_DEEPSEEK_V41_FUSED_MHC_FINISH_V2=1}"
: "${VLLM_DEEPSEEK_V41_FAST_MHC=1}"
: "${VLLM_DEEPSEEK_V41_MHC_SIDE_STREAM=1}"
: "${VLLM_DEEPSEEK_V41_FUSED_ROUTE=1}"
: "${VLLM_DEEPSEEK_V41_FAST_ROUTER=1}"
: "${VLLM_DEEPSEEK_V41_GATE_GEMV=0}"
: "${VLLM_DEEPSEEK_V41_ROUTER_MMA=0}"
: "${VLLM_DEEPSEEK_V41_ENGRAM_EARLY_GATHER=1}"
: "${VLLM_DEEPSEEK_V41_FUSED_ATTN_DECODE=1}"
: "${VLLM_DEEPSEEK_V41_ATTN_PIPELINE=1}"
: "${VLLM_DEEPSEEK_V41_SELECT_ONE_LAUNCH=1}"
: "${VLLM_DEEPSEEK_V41_SPLITKV_DECODE=1}"
: "${VLLM_DEEPSEEK_V41_DRAFT_PROLOGUE_FUSED=1}"
: "${VLLM_DEEPSEEK_V41_SWA_META_BATCH=1}"
: "${VLLM_ENGRAM_PLACEMENT=ssd}"
: "${VLLM_ENGRAM_ROW_CACHE_GIB=1.0}"
: "${DSV41_ENGRAM_DIR=$ENGRAM}"

PASSTHROUGH_VARS=(
  VLLM_USE_V2_MODEL_RUNNER
  VLLM_EXL3_HYBRID
  VLLM_EXL3_FAST_LOAD
  VLLM_EXL3_EXPERTS_CONTIGUOUS
  FITQ_ACT
  FITQ_DECODE_MAX_ROWS
  FITQ_PREFILL_ROWS
  FITQ_DEDUP_SUH
  FITQ_LIB
  DSV41_TP_PAD_GROUPS
  DSV41_VOCAB_PAD
  VLLM_SM80_ALLREDUCE
  VLLM_SM80_ALLREDUCE_COMPRESS
  VLLM_SM80_ALLREDUCE_ROUND_ONCE
  VLLM_SM80_FLAGS_TP3_KPAIR
  VLLM_SM80_FLAGS_TP3_SLOW_RANK
  VLLM_SM80_FLAGS_TP3_RING
  VLLM_SM80_FLAGS_TP3_RING_BF16_WO_B
  VLLM_SM80_PREFILL_REDUCE_OVERLAP
  VLLM_SM80_SHARD_ARGMAX
  VLLM_SM80_TUNING_FILE
  VLLM_DSPARK_ADAPTIVE_DEPTH
  VLLM_SM80_LIGHT_TIMING
  DSV41_MXFP4_DET
  DSV41_DET_ALIGN
  DSV41_MXFP4_FAST_DECODE
  DSV41_MXFP4_FAST_DECODE_MAX_M
  DSV41_MXFP4_FAST_DECODE_DQ
  VLLM_DSV41_MXFP8_LINEAR_MODE
  DSV41_FP8_GEMV_MAX_M
  DSV41_FP8_GEMV_SCRATCH_MB
  DSV41_FP8W_DUAL_BYTES
  DSV41_FP8W_DUAL_MAX_M
  VLLM_DEEPSEEK_V41_WO_A_GROUPED_GEMM
  VLLM_DEEPSEEK_V41_FAST_WO_A
  VLLM_DSV41_OFFLOAD_VISION_EMBED
  VLLM_DSV41_IN_GRAPH_TEXT_EMBED
  DSV41_FAIR
  DSV41_FAIR_CHUNK
  DSV41_FAIR_MAX_PARTIAL_PREFILLS
  VLLM_FAIR_PREFILL_SHORT_BYPASS
  VLLM_DEEPSEEK_V41_FUSED_MHC
  VLLM_DEEPSEEK_V41_FUSED_MHC_FINISH
  VLLM_DEEPSEEK_V41_FUSED_MHC_FINISH_V2
  VLLM_DEEPSEEK_V41_FAST_MHC
  VLLM_DEEPSEEK_V41_MHC_SIDE_STREAM
  VLLM_DEEPSEEK_V41_FUSED_ROUTE
  VLLM_DEEPSEEK_V41_FAST_ROUTER
  VLLM_DEEPSEEK_V41_GATE_GEMV
  VLLM_DEEPSEEK_V41_ROUTER_MMA
  VLLM_DEEPSEEK_V41_ENGRAM_EARLY_GATHER
  VLLM_DEEPSEEK_V41_FUSED_ATTN_DECODE
  VLLM_DEEPSEEK_V41_ATTN_PIPELINE
  VLLM_DEEPSEEK_V41_SELECT_ONE_LAUNCH
  VLLM_DEEPSEEK_V41_SPLITKV_DECODE
  VLLM_DEEPSEEK_V41_DRAFT_PROLOGUE_FUSED
  VLLM_DEEPSEEK_V41_SWA_META_BATCH
  VLLM_ENGRAM_PLACEMENT
  VLLM_ENGRAM_ROW_CACHE_GIB
  VLLM_ENGRAM_ROW_CACHE_PRELOAD
  VLLM_ENGRAM_DIRECT_READ
  DSV41_ENGRAM_DIR
  LMCACHE_CONFIG_FILE
  LMCACHE_USE_EXPERIMENTAL
)
for v in "${PASSTHROUGH_VARS[@]}"; do
  if [ -n "${!v+x}" ]; then
    ENV_ARGS+=(-e "${v}=${!v}")
  fi
done

COMPILATION_CONFIG="${COMPILATION_CONFIG:-${TP3_GRAPHS:-{\"mode\": 0, \"cudagraph_mode\": \"FULL_DECODE_ONLY\", \"cudagraph_capture_sizes\": [1,2,3,4,5,6,8,12,16,18,20,24]}}}"
SPECULATIVE_CONFIG="${SPECULATIVE_CONFIG:-{\"method\": \"dspark\", \"num_speculative_tokens\": ${SPEC_TOKENS}}}"

VLLM_ARGS=(
  serve "$MODEL"
  --served-model-name "$SERVED_MODEL_NAME"
  --host 0.0.0.0 --port "$PORT"
  --tensor-parallel-size 3 --pipeline-parallel-size 1
  --max-model-len "$MAX_MODEL_LEN"
  --max-num-seqs "$MAX_NUM_SEQS"
  --max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS"
  --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION"
  --kv-cache-dtype "$KV_CACHE_DTYPE"
  --quantization exl3
  --load-format exl3
  --enable-prefix-caching
  --async-scheduling
  --no-enable-extensible-kv-cache
  --mm-encoder-tp-mode data
  --tokenizer-mode deepseek_v41
  --enable-auto-tool-choice
  --tool-call-parser deepseek_v41
  --reasoning-parser deepseek_v41
  --compilation-config "$COMPILATION_CONFIG"
  --speculative-config "$SPECULATIVE_CONFIG"
)

if [ -n "$KV_OFFLOAD_GB" ] && [ "$KV_OFFLOAD_GB" != "0" ]; then
  VLLM_ARGS+=(--kv-offloading-backend "$KV_OFFLOADING_BACKEND" --kv-offloading-size "$KV_OFFLOAD_GB")
fi

EXTRA_MOUNTS=()
declare -A _SEEN_MOUNTS=()
if [ -d "$ROOT/profiles" ]; then
  EXTRA_MOUNTS+=(-v "$ROOT/profiles:/opt/vllm-ampere-next/profiles:ro")
fi
_add_ro_mount() {
  local d="$1"
  [ -n "$d" ] && [ -d "$d" ] || return 0
  [ -z "${_SEEN_MOUNTS[$d]+x}" ] || return 0
  _SEEN_MOUNTS["$d"]=1
  EXTRA_MOUNTS+=(-v "$d:$d:ro")
}
for m in ${EXTRA_RO_MOUNTS:-}; do
  _add_ro_mount "$m"
done
# Auto-mount external symlink targets under MODELS_DIR (common for hybrid shard trees).
if [ "${AUTO_SYMLINK_MOUNTS:-1}" = "1" ] && [ -d "$MODELS_DIR" ]; then
  while IFS= read -r target_dir; do
    [ -n "$target_dir" ] || continue
    case "$target_dir" in
      "$MODELS_DIR"|"$MODELS_DIR"/*) continue ;;
    esac
    covered=0
    for seen in "${!_SEEN_MOUNTS[@]}"; do
      case "$target_dir" in
        "$seen"|"$seen"/*) covered=1; break ;;
      esac
    done
    [ "$covered" = "0" ] && _add_ro_mount "$target_dir"
  done < <(find "$MODELS_DIR" -maxdepth 3 -type l -exec readlink -f {} \; 2>/dev/null | xargs -r -n1 dirname | sort -u)
fi

# shellcheck disable=SC2206
EXTRA_VLLM_ARR=(${EXTRA_VLLM_ARGS:-${EXTRA_ARGS:-}})

RUN=(
  docker run -d --name "$NAME"
  "${GPU_ARG[@]}"
  --ipc=host --cap-add SYS_NICE
  --ulimit memlock=-1 --ulimit stack=67108864
  -v "$MODELS_DIR:/models:ro"
  "${EXTRA_MOUNTS[@]}"
  -v "$CACHE_DIR/root-cache:/root/.cache"
  -v "$CACHE_DIR/triton:/root/.triton"
  -v "$CACHE_DIR/tilelang:/root/.tilelang"
  -p "$BIND:$PORT:$PORT"
  "${ENV_ARGS[@]}"
  --entrypoint vllm
  "$IMAGE"
  "${VLLM_ARGS[@]}"
  "${EXTRA_VLLM_ARR[@]}"
)

if [ "$DRY_RUN" = "1" ]; then
  printf '%q ' "${RUN[@]}"
  echo
  exit 0
fi

"${RUN[@]}" >/dev/null
echo "started $NAME (tp3 v2) on $BIND:$PORT; logs: docker logs -f $NAME"
