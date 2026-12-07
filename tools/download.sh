#!/usr/bin/env bash
# Download everything the 3x80GB hybrid checkpoint needs into $MODELS_DIR (~396 GiB total), then assemble it:
#   1. 33 custom routed-expert shards (~142.9 GiB) — default: FITQ 1.0 SyAv (r1-fitq33, KL 0.0325) from
#      $FITQ_HF_REPO; set WEIGHT_FORMAT=a4nx in .env to pull legacy v1 A4NX shards from $A4NX_HF_REPO
#   2. deepseek-ai/DeepSeek-V4.1-Flash-1017 (MIT): FP8 dense/MTP/vision + 7 native MXFP4 layers
#      [9, 24, 25, 26, 28, 29, 35] + tokenizer (~64.6 GiB via HTTP range requests)
#   3. deepseek-ai/DeepSeek-V4.1-Flash-1017 Engram tables: shards 47 and 48 (~189 GiB; streamed from NVMe)
#   4. Zero-copy symlink assembly into $MODELS_DIR/DeepSeek-V4.1-Flash-1017-hybrid
#
# Resumable: re-run after an interruption. PARALLEL (default 4) sets concurrent downloads.
# Set HF_TOKEN in .env if accessing a private Hugging Face repo.
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f .env ] && set -a && . ./.env && set +a

M=${MODELS_DIR:?set MODELS_DIR in .env}
P=${PARALLEL:-4}
FMT=${WEIGHT_FORMAT:-fitq}
FITQ_REPO=${FITQ_HF_REPO:-Mbelli1/DeepSeek-V4.1-Flash-1017-FITQ-3.0bpw-3x80GB}
FITQ_REV=${FITQ_HF_REV:-main}
A4NX_REPO=${A4NX_HF_REPO:-Mbelli1/DeepSeek-V4.1-Flash-1017-A4NX-3.0bpw-3x80GB}
A4NX_REV=${A4NX_HF_REV:-main}
OFF_REPO=deepseek-ai/DeepSeek-V4.1-Flash-1017
OFF_REV=${OFFICIAL_REV:-1bae0e1088993b9b82de08f59de5be5a34e42170}

OFF=$M/DeepSeek-V4.1-Flash-1017-official
ENG=$M/DeepSeek-V4.1-Flash-1017-engram

export AUTH_HDR="${HF_TOKEN:+Authorization: Bearer $HF_TOKEN}"

fetch() {
  local repo=$1 rev=$2 remote=$3 local_path=$4
  mkdir -p "$(dirname "$local_path")"
  for _ in 1 2 3 4 5; do
    if curl -sfL -C - --retry 3 ${AUTH_HDR:+-H "$AUTH_HDR"} -o "$local_path" \
         "https://huggingface.co/$repo/resolve/$rev/$remote"; then
      echo "ok   $repo/$remote"
      return 0
    fi
    sleep 5
  done
  echo "FAIL $repo/$remote"
  return 1
}
export -f fetch

if [ "$FMT" = "fitq" ]; then
  SHARD_DIR=$M/DeepSeek-V4.1-Flash-1017-FITQ-shards
  mkdir -p "$SHARD_DIR" "$OFF" "$ENG"
  echo "== 1/4 FITQ 1.0 SyAv routed-expert shards (33 layers, ~143 GiB) -> $SHARD_DIR"
  SHARDS=(
    L00-fitq-t2p5dt3 L01-fitq-t2p5dt3 L02-fitq-t2p5dt3 L03-fitq-t2p5dt3 L04-fitq-t2p5dt3 L05-fitq-t2p5dt3
    L06-fitq-t2p5dt3 L07-fitq-t2p5dt3 L08-fitq-t2p5dt3 L10-fitq-t2p5dt3 L11-fitq-t2p5dt3 L12-fitq-t2p5dt3
    L13-fitq-t2p5dt3 L14-fitq-t2p5dt3 L15-fitq-t2p5dt3 L16-fitq-t2p5dt3 L17-fitq-t2p5dt3 L18-fitq-t2p5dt3
    L19-fitq-t2p5dt3 L20-fitq-t2p5dt3 L21-fitq-t2p5dt3 L22-fitq-t3      L23-fitq-t2p5dt3 L27-fitq-t3
    L30-fitq-t2p5dt3 L31-fitq-t2p5dt3 L32-fitq-t2p5dt3 L33-fitq-t2p5dt3 L34-fitq-t2p5dt3 L36-fitq-t3
    L37-fitq-t3      L38-fitq-t3      L39-fitq-t3
  )
  printf '%s\n' "${SHARDS[@]}" | xargs -P "$P" -I{} bash -c \
    'fetch "$0" "$1" "shards/$3.safetensors" "$2/$3.safetensors"' "$FITQ_REPO" "$FITQ_REV" "$SHARD_DIR" {}
elif [ "$FMT" = "a4nx" ]; then
  SHARD_DIR=$M/DeepSeek-V4.1-Flash-1017-A4NX-shards
  mkdir -p "$SHARD_DIR" "$OFF" "$ENG"
  echo "== 1/4 A4NX routed-expert shards (33 layers, ~143 GiB, legacy v1) -> $SHARD_DIR"
  SHARDS=(
    L00-2.5d3.0 L01-2.5d3.0 L02-2.5d3.0 L03-2.5d3.0 L04-2.5d3.0 L05-2.5d3.0
    L06-2.5d3.0 L07-2.5d3.0 L08-2.5d3.0 L10-2.5d3.0 L11-2.5d3.0 L12-2.5d3.0
    L13-2.5d3.0 L14-2.5d3.0 L15-2.5d3.0 L16-2.5d3.0 L17-2.5d3.0 L18-2.5d3.0
    L19-2.5d3.0 L20-2.5d3.0 L21-2.5d3.0 L22-3.0     L23-2.5d3.0 L27-3.0
    L30-2.5d3.0 L31-2.5d3.0 L32-2.5d3.0 L33-2.5d3.0 L34-2.5d3.0 L36-3.0
    L37-3.0     L38-3.0     L39-3.0
  )
  printf '%s\n' "${SHARDS[@]}" | xargs -P "$P" -I{} bash -c \
    'fetch "$0" "$1" "shards/$3.safetensors" "$2/$3.safetensors"' "$A4NX_REPO" "$A4NX_REV" "$SHARD_DIR" {}
else
  echo "ERROR: WEIGHT_FORMAT must be 'fitq' or 'a4nx', got '$FMT'" >&2
  exit 2
fi

echo "== 2/4 Official FP8 dense + MTP + vision + 7 native MXFP4 layers (~64.6 GiB) -> $OFF"
python3 tools/fetch_official_tensors.py "$OFF" "$OFF_REV"

echo "== 3/4 Official Engram tables (~189 GiB) -> $ENG"
printf '%s\n' model-00047-of-00048.safetensors model-00048-of-00048.safetensors model.safetensors.index.json config.json |
  xargs -P 2 -I{} bash -c 'fetch "$0" "$1" "$3" "$2/$3"' "$OFF_REPO" "$OFF_REV" "$ENG" {}

echo "== 4/4 Assemble hybrid view ($FMT)"
python3 tools/make_hybrid.py "$M" tools/quantization_config.json "$FMT"
echo "Ready: $M/DeepSeek-V4.1-Flash-1017-hybrid ($FMT)"
