# syntax=docker/dockerfile:1
# Reproducible standalone v4 V2 engine image for DeepSeek-V4.1-Flash-1017 on 3x 80 GB sm_80 (TP3).
#
# Built 100% from public Docker Hub + pinned public GitHub commits (zero GPU required during build):
#   - Base: vllm/vllm-openai:v0.35.0-x86_64
#   - vLLM V2 fork: kprinssu/vllm-170hx main (e08c147b9, upstream vLLM 5799338f25 precompiled wheel)
#   - Ampere sm_80 plugin: Morrowmake vllm-sm80 (kp/plugin-937ab3837e, 8b9ac040c) + _exl3_C & _ampere_marlin_C
#   - LMCache 0.5.9 + sliding-window block rounding patch + native V2 OffloadingConnector
#   - Compiled sm_80 extensions (csrc_ext/):
#       1. _a4nx_ds41_C.so             (FITQ 1.0 SyAv cb=5 + A4NX cb=4 INT8/H128 MoE kernels, 0 spills)
#       2. _mxfix_C.so                 (Deterministic data-parallel MXFP4 Marlin MoE GEMM, -DMXFIX_DP)
#       3. _dsv41_mxfp4_fast_C.abi3.so (Fast deterministic MXFP4 decode GEMM + ksum for TP3/TP4)
#   - Python V2/TP3 overlay (overlay/): TP3 head/vocab padding, cut-through ring3/kPair/CeRing(3) all-reduce,
#     FP8 GEMV dense linear, vision host offload, fair prefill/decode chunking, and fixed DSpark adaptive depth.

ARG BASE=vllm/vllm-openai:v0.35.0-x86_64@sha256:6c27307dbe2b3a583956105529245b6a5d06c69c8892f538a049468321ca06d2
ARG MAX_JOBS=16
ARG VLLM_MAIN_COMMIT=e08c147b9298e5008d9d0ee82846b4d694ba5e58
ARG VLLM_SM80_COMMIT=8b9ac040c8887fcdba02e5fa3ace01d6a531ae45
ARG VLLM_WHEEL_COMMIT=5799338f25e53178765f3878425e29b81eedd6ad
ARG VLLM_PRETEND_VERSION=0.35.0rc1.dev559+g5799338f2.ampere

# ------------------------------------------------------------------------------
# Stage 0: Fetch pinned public upstream trees (vllm-main + vllm-sm80).
FROM ${BASE} AS src
ARG VLLM_MAIN_COMMIT
ARG VLLM_SM80_COMMIT
RUN set -eu; \
    mkdir -p /src/vllm-main /src/vllm-sm80; \
    curl -fsSL --retry 3 -o /tmp/vllm-main.tar.gz \
      "https://codeload.github.com/kprinssu/vllm-170hx/tar.gz/${VLLM_MAIN_COMMIT}"; \
    tar -xzf /tmp/vllm-main.tar.gz --strip-components=1 -C /src/vllm-main; \
    rm -f /tmp/vllm-main.tar.gz; \
    curl -fsSL --retry 3 -o /tmp/vllm-sm80.tar.gz \
      "https://codeload.github.com/kprinssu/vllm-170hx/tar.gz/${VLLM_SM80_COMMIT}"; \
    tar -xzf /tmp/vllm-sm80.tar.gz --strip-components=1 -C /src/vllm-sm80; \
    rm -f /tmp/vllm-sm80.tar.gz

# ------------------------------------------------------------------------------
# Stage 1: Build vllm wheel from kprinssu/vllm-170hx main using upstream
# precompiled sm_80 extensions + Rust frontend for exact commit 5799338f25.
FROM ${BASE} AS vllm-wheel
ARG VLLM_WHEEL_COMMIT
ARG VLLM_PRETEND_VERSION
ENV CUDA_VISIBLE_DEVICES="" \
    TORCH_CUDA_ARCH_LIST=8.0 \
    CUDA_HOME=/usr/local/cuda
WORKDIR /build/vllm-main
RUN pip install --no-cache-dir setuptools-rust setuptools-scm
COPY --from=src /src/vllm-main /build/vllm-main
RUN set -eu; \
    VLLM_USE_PRECOMPILED=1 \
    VLLM_PRECOMPILED_WHEEL_COMMIT="${VLLM_WHEEL_COMMIT}" \
    SETUPTOOLS_SCM_PRETEND_VERSION="${VLLM_PRETEND_VERSION}" \
    pip wheel --no-cache-dir --no-deps --no-build-isolation -w /wheels .

# ------------------------------------------------------------------------------
# Stage 2: Compile vllm-sm80 native sm_80 extensions (_exl3_C, _ampere_marlin_C)
# and package vllm-sm80 wheel (CPU-only, no GPU needed).
FROM ${BASE} AS sm80-wheel
ARG MAX_JOBS
ENV CUDA_VISIBLE_DEVICES="" \
    TORCH_CUDA_ARCH_LIST=8.0 \
    CUDA_HOME=/usr/local/cuda \
    MAX_JOBS=${MAX_JOBS}
WORKDIR /build/vllm-sm80
COPY --from=src /src/vllm-sm80 /build/vllm-sm80
RUN set -eu; \
    SP="$(python3 -c 'import sysconfig; print(sysconfig.get_path("platlib"))')"; \
    for f in "${SP}"/nvidia/cu13/include/*; do \
      b="$(basename "$f")"; \
      [ -e "/usr/local/cuda/include/${b}" ] || ln -s "$f" "/usr/local/cuda/include/${b}"; \
    done; \
    mkdir -p /tmp/cudastub; \
    ln -sf /usr/local/cuda/lib64/stubs/libcuda.so /tmp/cudastub/libcuda.so.1; \
    LD_LIBRARY_PATH="/tmp/cudastub:${LD_LIBRARY_PATH:-}" \
      python3 csrc/exl3/build_standalone.py --out vllm_sm80 --build-dir /tmp/build-exl3; \
    LD_LIBRARY_PATH="/tmp/cudastub:${LD_LIBRARY_PATH:-}" \
      VLLM_AMPERE_MARLIN_BUILD=1 python3 csrc/ampere_marlin/build_standalone.py --out vllm_sm80 --build-dir /tmp/build-marlin; \
    pip wheel --no-cache-dir --no-deps --no-build-isolation -w /wheels .

# ------------------------------------------------------------------------------
# Stage 3: Clean runtime base (vllm + vllm-sm80 + LMCache 0.5.9).
FROM ${BASE} AS base
ENV TORCH_CUDA_ARCH_LIST=8.0 \
    CUDA_HOME=/usr/local/cuda \
    VLLM_AMPERE_NEXT_BASE=1

COPY --from=vllm-wheel /wheels /tmp/vllm-wheels
COPY --from=sm80-wheel /wheels /tmp/sm80-wheels
RUN set -eu; \
    pip uninstall -y vllm; \
    pip install --no-cache-dir --no-deps /tmp/vllm-wheels/*.whl /tmp/sm80-wheels/*.whl; \
    find /tmp/vllm-wheels /tmp/sm80-wheels -delete; \
    SP="$(python3 -c 'import sysconfig; print(sysconfig.get_path("platlib"))')"; \
    for f in "${SP}"/nvidia/cu13/include/*; do \
      b="$(basename "$f")"; \
      [ -e "/usr/local/cuda/include/${b}" ] || ln -s "$f" "/usr/local/cuda/include/${b}"; \
    done; \
    if [ -x "${SP}/vllm/vllm-rs" ]; then ln -sf "${SP}/vllm/vllm-rs" /usr/local/bin/vllm-rs; fi

COPY --from=src /src/vllm-main/docker/hagane/patch_sw_round_up.py /tmp/patch_sw_round_up.py
RUN set -eu; \
    pip install --no-cache-dir --no-deps "lmcache==0.5.9"; \
    SP="$(python3 -c 'import sysconfig; print(sysconfig.get_path("platlib"))')"; \
    python3 /tmp/patch_sw_round_up.py "${SP}/lmcache"; \
    rm -f /tmp/patch_sw_round_up.py

COPY --from=src /src/vllm-main/docker/hagane/moe-configs/ /opt/hagane/moe-configs/
RUN set -eu; \
    SP="$(python3 -c 'import sysconfig; print(sysconfig.get_path("platlib"))')"; \
    cp -v /opt/hagane/moe-configs/*.json "${SP}/vllm/model_executor/layers/fused_moe/configs/"

COPY --from=src /src/vllm-sm80/tests /opt/vllm-sm80-tests
COPY --from=src /src/vllm-sm80/licenses /opt/vllm-sm80-licenses

COPY docker/verify_base.py /tmp/verify_base.py
RUN set -eu; \
    mkdir -p /tmp/cudastub; \
    ln -sf /usr/local/cuda/lib64/stubs/libcuda.so /tmp/cudastub/libcuda.so.1; \
    LD_LIBRARY_PATH="/tmp/cudastub:${LD_LIBRARY_PATH:-}" CUDA_VISIBLE_DEVICES="" python3 /tmp/verify_base.py; \
    rm -f /tmp/cudastub/libcuda.so.1 /tmp/verify_base.py && rmdir /tmp/cudastub

# ------------------------------------------------------------------------------
# Stage 4: Compile DS4.1 sm_80 CUDA extensions (_a4nx_ds41_C, _mxfix_C, _dsv41_mxfp4_fast_C).
FROM base AS ext-builder
ARG MAX_JOBS
ENV CUDA_VISIBLE_DEVICES="" \
    TORCH_CUDA_ARCH_LIST=8.0 \
    CUDA_HOME=/usr/local/cuda \
    MAX_JOBS=${MAX_JOBS}

WORKDIR /build/csrc_ext
RUN set -eu; \
    mkdir -p /tmp/cudastub /opt/vllm-ampere-next/lib /opt/vllm-ampere-next/licenses; \
    ln -sf /usr/local/cuda/lib64/stubs/libcuda.so /tmp/cudastub/libcuda.so.1

# 1. A4NX cb=4 + FITQ 1.0 SyAv cb=5 INT8/H128 MoE kernels
COPY csrc_ext/a4nx /build/csrc_ext/a4nx
RUN set -eu; \
    LD_LIBRARY_PATH="/tmp/cudastub:${LD_LIBRARY_PATH:-}" \
      python3 a4nx/build_a4nx.py --out /tmp/out-a4nx --build-dir /tmp/build-a4nx; \
    cp -v /tmp/out-a4nx/_a4nx_ds41_C.so /opt/vllm-ampere-next/lib/_a4nx_ds41_C.so; \
    cp -v /tmp/out-a4nx/ptxas.txt /opt/vllm-ampere-next/lib/a4nx_ptxas.txt; \
    cp -v a4nx/LICENSE /opt/vllm-ampere-next/licenses/a4nx.LICENSE; \
    cp -v a4nx/NOTICE.upstream /opt/vllm-ampere-next/licenses/a4nx.NOTICE.upstream

# 2. Deterministic data-parallel MXFP4 Marlin MoE GEMM (-DMXFIX_DP)
COPY csrc_ext/mxfix /build/csrc_ext/mxfix
RUN set -eu; \
    LD_LIBRARY_PATH="/tmp/cudastub:${LD_LIBRARY_PATH:-}" \
      python3 mxfix/build.py --out /tmp/out-mxfix --build-dir /tmp/build-mxfix; \
    cp -v /tmp/out-mxfix/_mxfix_C.so /opt/vllm-ampere-next/lib/_mxfix_C.so

# 3. Fast deterministic MXFP4 MoE decode GEMM + ksum for TP3/TP4
COPY csrc_ext/mxfp4fast /build/csrc_ext/mxfp4fast
RUN set -eu; \
    LD_LIBRARY_PATH="/tmp/cudastub:${LD_LIBRARY_PATH:-}" \
      python3 mxfp4fast/build.py --out /tmp/out-mxfp4fast --build-dir /tmp/build-mxfp4fast; \
    cp -v /tmp/out-mxfp4fast/_dsv41_mxfp4_fast_C.abi3.so /opt/vllm-ampere-next/lib/_dsv41_mxfp4_fast_C.abi3.so; \
    cp -v /tmp/out-mxfp4fast/resources.txt /opt/vllm-ampere-next/lib/mxfp4fast_resources.txt; \
    cp -v mxfp4fast/csrc/LICENSE /opt/vllm-ampere-next/licenses/mxfp4fast.LICENSE

# ------------------------------------------------------------------------------
# Stage 5: Final clean runtime image with compiled extensions, TP3 profiles, and Python overlay.
FROM base AS final
COPY --from=ext-builder /opt/vllm-ampere-next /opt/vllm-ampere-next
COPY csrc_ext/verify_ext.py /tmp/verify_ext.py

RUN set -eu; \
    mkdir -p /opt/a4nx-ds41/lib /opt/mxfix /opt/dsv41-mxfp4-fast /tmp/cudastub; \
    ln -sf /opt/vllm-ampere-next/lib/_a4nx_ds41_C.so /opt/a4nx-ds41/lib/_a4nx_ds41_C.so; \
    ln -sf /opt/vllm-ampere-next/lib/_mxfix_C.so /opt/mxfix/_mxfix_C.so; \
    ln -sf /opt/vllm-ampere-next/lib/_dsv41_mxfp4_fast_C.abi3.so /opt/dsv41-mxfp4-fast/_dsv41_mxfp4_fast_C.abi3.so; \
    ln -sf /usr/local/cuda/lib64/stubs/libcuda.so /tmp/cudastub/libcuda.so.1; \
    LD_LIBRARY_PATH="/tmp/cudastub:${LD_LIBRARY_PATH:-}" CUDA_VISIBLE_DEVICES="" python3 /tmp/verify_ext.py; \
    rm -f /tmp/cudastub/libcuda.so.1 /tmp/verify_ext.py && rmdir /tmp/cudastub

COPY profiles /opt/vllm-ampere-next/profiles

COPY overlay /tmp/vllm-ampere-overlay
RUN set -eu; \
    python3 /tmp/vllm-ampere-overlay/apply_overlay.py /tmp/vllm-ampere-overlay; \
    find /tmp/vllm-ampere-overlay -depth -delete
