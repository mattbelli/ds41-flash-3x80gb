#!/usr/bin/env bash
# Download everything the 3x80GB hybrid checkpoint needs into $MODELS_DIR (~398 GiB total), then assemble it.
#
# Presets (set WEIGHT_PRESET in .env; default: hyb6mx-14t3):
#   hyb6mx-14t3    (v3 default): 6 MXFP4 + 14 FITQ t3 + 20 FITQ 2.5d3.0  (KL 0.0307, 1.99 GiB / 2.00x KV @ 524K)
#   hyb6mx-dropL35 (max KV)    : 6 MXFP4 + 10 FITQ t3 + 24 FITQ 2.5d3.0  (KL 0.0324, 2.69 GiB / 2.71x KV @ 524K)
#   r1-fitq33      (v2 classic): 7 MXFP4 +  6 FITQ t3 + 27 FITQ 2.5d3.0  (KL 0.0325, 2.56 GiB / 2.56x KV @ 524K)
#   all40-t3       (pure 3.0)  : 0 MXFP4 + 40 FITQ t3                    (KL 0.0359, 2.33 GiB / 2.35x KV @ 524K)
#   r1-all-tc      (legacy v1) : 7 MXFP4 +  6 A4NX 3.0 + 27 A4NX 2.5d3.0 (KL 0.0378, 2.56 GiB / 2.56x KV @ 524K)
#
# Legacy WEIGHT_FORMAT=a4nx is still honoured when WEIGHT_PRESET is unset.
# Resumable: re-run after an interruption or when switching presets (already-downloaded shards are reused).
# PARALLEL (default 4) sets concurrent downloads. Set HF_TOKEN in .env for higher Hugging Face rate limits.
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f .env ] && set -a && . ./.env && set +a

M=${MODELS_DIR:?set MODELS_DIR in .env}
P=${PARALLEL:-4}
if [ -n "${WEIGHT_PRESET:-}" ]; then
  PRESET=$WEIGHT_PRESET
elif [ "${WEIGHT_FORMAT:-}" = "a4nx" ]; then
  PRESET=r1-all-tc
else
  PRESET=hyb6mx-14t3
fi

FITQ_T3_REPO=${FITQ_T3_HF_REPO:-Mbelli1/DeepSeek-V4.1-Flash-1017-FITQ-3.0bpw}
FITQ_T3_REV=${FITQ_T3_HF_REV:-main}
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

fetch_list() {
  local repo=$1 rev=$2 dst_dir=$3
  shift 3
  [ "$#" -eq 0 ] && return 0
  printf '%s\n' "$@" | xargs -P "$P" -I{} bash -c \
    'fetch "$0" "$1" "shards/$3.safetensors" "$2/$3.safetensors"' "$repo" "$rev" "$dst_dir" {}
}

case "$PRESET" in
  hyb6mx-14t3)
    SHARD_DIR=$M/DeepSeek-V4.1-Flash-1017-FITQ-shards
    MXFP4_CSV="9,24,25,26,28,29"
    mkdir -p "$SHARD_DIR" "$OFF" "$ENG"
    echo "== 1/4 FITQ 1.0 SyAv shards for hyb6mx-14t3 (14x t3 + 20x 2.5d3.0, ~151.3 GiB) -> $SHARD_DIR"
    T3_SHARDS=(
      L21-fitq-t3 L22-fitq-t3 L23-fitq-t3 L27-fitq-t3 L30-fitq-t3 L31-fitq-t3 L32-fitq-t3
      L33-fitq-t3 L34-fitq-t3 L35-fitq-t3 L36-fitq-t3 L37-fitq-t3 L38-fitq-t3 L39-fitq-t3
    )
    T25_SHARDS=(
      L00-fitq-t2p5dt3 L01-fitq-t2p5dt3 L02-fitq-t2p5dt3 L03-fitq-t2p5dt3 L04-fitq-t2p5dt3
      L05-fitq-t2p5dt3 L06-fitq-t2p5dt3 L07-fitq-t2p5dt3 L08-fitq-t2p5dt3 L10-fitq-t2p5dt3
      L11-fitq-t2p5dt3 L12-fitq-t2p5dt3 L13-fitq-t2p5dt3 L14-fitq-t2p5dt3 L15-fitq-t2p5dt3
      L16-fitq-t2p5dt3 L17-fitq-t2p5dt3 L18-fitq-t2p5dt3 L19-fitq-t2p5dt3 L20-fitq-t2p5dt3
    )
    fetch_list "$FITQ_T3_REPO" "$FITQ_T3_REV" "$SHARD_DIR" "${T3_SHARDS[@]}"
    fetch_list "$FITQ_REPO"    "$FITQ_REV"    "$SHARD_DIR" "${T25_SHARDS[@]}"
    ;;

  hyb6mx-dropL35)
    SHARD_DIR=$M/DeepSeek-V4.1-Flash-1017-FITQ-shards
    MXFP4_CSV="9,24,25,26,28,29"
    mkdir -p "$SHARD_DIR" "$OFF" "$ENG"
    echo "== 1/4 FITQ 1.0 SyAv shards for hyb6mx-dropL35 (10x t3 + 24x 2.5d3.0, ~149.2 GiB) -> $SHARD_DIR"
    T3_SHARDS=(
      L22-fitq-t3 L27-fitq-t3 L30-fitq-t3 L31-fitq-t3 L32-fitq-t3
      L35-fitq-t3 L36-fitq-t3 L37-fitq-t3 L38-fitq-t3 L39-fitq-t3
    )
    T25_SHARDS=(
      L00-fitq-t2p5dt3 L01-fitq-t2p5dt3 L02-fitq-t2p5dt3 L03-fitq-t2p5dt3 L04-fitq-t2p5dt3
      L05-fitq-t2p5dt3 L06-fitq-t2p5dt3 L07-fitq-t2p5dt3 L08-fitq-t2p5dt3 L10-fitq-t2p5dt3
      L11-fitq-t2p5dt3 L12-fitq-t2p5dt3 L13-fitq-t2p5dt3 L14-fitq-t2p5dt3 L15-fitq-t2p5dt3
      L16-fitq-t2p5dt3 L17-fitq-t2p5dt3 L18-fitq-t2p5dt3 L19-fitq-t2p5dt3 L20-fitq-t2p5dt3
      L21-fitq-t2p5dt3 L23-fitq-t2p5dt3 L33-fitq-t2p5dt3 L34-fitq-t2p5dt3
    )
    fetch_list "$FITQ_T3_REPO" "$FITQ_T3_REV" "$SHARD_DIR" "${T3_SHARDS[@]}"
    fetch_list "$FITQ_REPO"    "$FITQ_REV"    "$SHARD_DIR" "${T25_SHARDS[@]}"
    ;;

  r1-fitq33|fitq)
    PRESET=r1-fitq33
    SHARD_DIR=$M/DeepSeek-V4.1-Flash-1017-FITQ-shards
    MXFP4_CSV="9,24,25,26,28,29,35"
    mkdir -p "$SHARD_DIR" "$OFF" "$ENG"
    echo "== 1/4 FITQ 1.0 SyAv shards for r1-fitq33 (6x t3 + 27x 2.5d3.0, ~142.9 GiB) -> $SHARD_DIR"
    SHARDS=(
      L00-fitq-t2p5dt3 L01-fitq-t2p5dt3 L02-fitq-t2p5dt3 L03-fitq-t2p5dt3 L04-fitq-t2p5dt3 L05-fitq-t2p5dt3
      L06-fitq-t2p5dt3 L07-fitq-t2p5dt3 L08-fitq-t2p5dt3 L10-fitq-t2p5dt3 L11-fitq-t2p5dt3 L12-fitq-t2p5dt3
      L13-fitq-t2p5dt3 L14-fitq-t2p5dt3 L15-fitq-t2p5dt3 L16-fitq-t2p5dt3 L17-fitq-t2p5dt3 L18-fitq-t2p5dt3
      L19-fitq-t2p5dt3 L20-fitq-t2p5dt3 L21-fitq-t2p5dt3 L22-fitq-t3      L23-fitq-t2p5dt3 L27-fitq-t3
      L30-fitq-t2p5dt3 L31-fitq-t2p5dt3 L32-fitq-t2p5dt3 L33-fitq-t2p5dt3 L34-fitq-t2p5dt3 L36-fitq-t3
      L37-fitq-t3      L38-fitq-t3      L39-fitq-t3
    )
    fetch_list "$FITQ_REPO" "$FITQ_REV" "$SHARD_DIR" "${SHARDS[@]}"
    ;;

  all40-t3)
    SHARD_DIR=$M/DeepSeek-V4.1-Flash-1017-FITQ-shards
    MXFP4_CSV=""
    mkdir -p "$SHARD_DIR" "$OFF" "$ENG"
    echo "== 1/4 FITQ 1.0 SyAv all-40 3.0 bpw shards (40x t3, 190.5 GiB) -> $SHARD_DIR"
    T3_SHARDS=()
    for L in $(seq -w 0 39); do T3_SHARDS+=("L${L}-fitq-t3"); done
    fetch_list "$FITQ_T3_REPO" "$FITQ_T3_REV" "$SHARD_DIR" "${T3_SHARDS[@]}"
    ;;

  r1-all-tc|a4nx)
    PRESET=r1-all-tc
    SHARD_DIR=$M/DeepSeek-V4.1-Flash-1017-A4NX-shards
    MXFP4_CSV="9,24,25,26,28,29,35"
    mkdir -p "$SHARD_DIR" "$OFF" "$ENG"
    echo "== 1/4 A4NX routed-expert shards (33 layers, ~142.9 GiB, legacy v1) -> $SHARD_DIR"
    SHARDS=(
      L00-2.5d3.0 L01-2.5d3.0 L02-2.5d3.0 L03-2.5d3.0 L04-2.5d3.0 L05-2.5d3.0
      L06-2.5d3.0 L07-2.5d3.0 L08-2.5d3.0 L10-2.5d3.0 L11-2.5d3.0 L12-2.5d3.0
      L13-2.5d3.0 L14-2.5d3.0 L15-2.5d3.0 L16-2.5d3.0 L17-2.5d3.0 L18-2.5d3.0
      L19-2.5d3.0 L20-2.5d3.0 L21-2.5d3.0 L22-3.0     L23-2.5d3.0 L27-3.0
      L30-2.5d3.0 L31-2.5d3.0 L32-2.5d3.0 L33-2.5d3.0 L34-2.5d3.0 L36-3.0
      L37-3.0     L38-3.0     L39-3.0
    )
    fetch_list "$A4NX_REPO" "$A4NX_REV" "$SHARD_DIR" "${SHARDS[@]}"
    ;;

  *)
    echo "ERROR: unknown WEIGHT_PRESET '$PRESET' (expected: hyb6mx-14t3, hyb6mx-dropL35, r1-fitq33, all40-t3, r1-all-tc)" >&2
    exit 2
    ;;
esac

echo "== 2/4 Official FP8 dense + MTP + vision + native MXFP4 layers [${MXFP4_CSV:-none}] -> $OFF"
python3 tools/fetch_official_tensors.py "$OFF" "$OFF_REV" --mxfp4 "$MXFP4_CSV"

echo "== 3/4 Official Engram tables (~189 GiB) -> $ENG"
printf '%s\n' model-00047-of-00048.safetensors model-00048-of-00048.safetensors model.safetensors.index.json config.json |
  xargs -P 2 -I{} bash -c 'fetch "$0" "$1" "$3" "$2/$3"' "$OFF_REPO" "$OFF_REV" "$ENG" {}

echo "== 4/4 Assemble hybrid view ($PRESET)"
python3 tools/make_hybrid.py "$M" tools/quantization_config.json --preset "$PRESET"
echo "Ready: $M/DeepSeek-V4.1-Flash-1017-hybrid ($PRESET)"
