# syntax=docker/dockerfile:1
# DeepSeek-V4.1-Flash-1017 TP3 serving engine for 3x 80 GB NVIDIA CMP 170HX (sm_80).
#
# Reproducible source build starting from the official vLLM DeepSeek-V4.1 image plus pinned
# upstream commits (including GNmac-lab's 4-card recipe base) plus this repository's TP3,
# deterministic MXFP4, fast MXFP4 decode, vision host-offload, fair scheduler, and A4NX
# split-rate (2.5 / 3.0 / 2.5d3.0) extensions.
#
# See NOTICE.md for every upstream component, commit SHA, licence, and modification.
# Build with: ./docker/build.sh
ARG BASE=vllm/vllm-openai@sha256:00d577a6a63281e15336029d5bcee4e9a2cf182214a4f20ba6111b1c8e79893d
ARG MAX_JOBS=10

# ---------------------------------------------------------------------------------------------------------------
# Upstream sources, each fetched at an exact commit SHA.
FROM ${BASE} AS src
WORKDIR /src
RUN set -eu; \
    fetch() { mkdir -p "$1"; curl -fsSL "https://codeload.github.com/$2/tar.gz/$3" | tar xz -C "$1" --strip-components=1; }; \
    fetch gnmac        GNmac-lab/deepseek-v41-flash-1017-cmp170hx cad5cc68dc05ee1f3904ed691faa2240c152e92d; \
    fetch dsv41reap-pp zebgop-ops/dsv41reap-pp                    138e74881130a1510b8bcf22cc01456bd6e46219; \
    fetch kaka         kaka86mm/dsv41-flash-pp4-170hx             950f4c003c074be9434735a37ec67466559909ec; \
    fetch exllamav3    turboderp-org/exllamav3                    d3739fd393337b1ff4d6c2a342b12f0c87a9592f; \
    fetch vllm-exl3    vcruz305/vllm-exl3                         223e246ff8da552d2ace976c4bcbed804a8ec04c; \
    fetch tc-moe       CurtisAccelerate/DeepSeekv41-Flash-EXL3-TC-MoE 88eb6e13de0ea5491579fddb195116a4176f4bc7; \
    fetch flashinfer   flashinfer-ai/flashinfer                   946200de1ae94fc93fdd0926f0a13afd1fa7f0f1; \
    mkdir -p fipcie/data/csrc fipcie/data/include/flashinfer/comm fipcie/jit fipcie/trace/templates fipcie/comm; \
    cp flashinfer/flashinfer/comm/pcie_ipc_*.py fipcie/comm/; \
    cp flashinfer/flashinfer/jit/comm.py fipcie/jit/; \
    cp flashinfer/flashinfer/trace/templates/comm.py fipcie/trace/templates/; \
    cp flashinfer/csrc/pcie_ipc_all_reduce.cu fipcie/data/csrc/; \
    cp flashinfer/include/flashinfer/comm/pcie_ipc_all_reduce.cuh fipcie/data/include/flashinfer/comm/; \
    rm -rf flashinfer

# ---------------------------------------------------------------------------------------------------------------
# exllamav3 extension with GNmac's cooperative MoE decode kernel patches (built separately for clean layering).
FROM ${BASE} AS exl3ext
ARG MAX_JOBS
COPY --from=src /src/exllamav3 /tmp/exllamav3
COPY --from=src /src/gnmac/patches /tmp/gnmac-patches
ENV TORCH_CUDA_ARCH_LIST=8.0
RUN set -eu; Q=/tmp/exllamav3/exllamav3/exllamav3_ext/quant; P=/tmp/gnmac-patches; \
    cp -n /usr/local/lib/python3.12/dist-packages/nvidia/cu13/include/*.h /usr/local/cuda/include/; \
    python3 $P/patch_coop_branchfree.py $Q/exl3_moe_coop_kernel.cuh; \
    python3 $P/patch_coop_down_wide16.py $Q/exl3_moe_coop_kernel.cuh $Q/exl3_moe_coop.cu; \
    python3 $P/patch_coop_down_epilogue.py $Q/exl3_moe_coop_kernel.cuh $Q/exl3_moe_coop.cu; \
    python3 $P/patch_coop_mma_swap.py $Q/exl3_moe_coop_kernel.cuh; \
    python3 $P/patch_coop_widths.py /tmp/exllamav3/exllamav3/exllamav3_ext; \
    python3 $P/patch_coop_ptr.py $Q/exl3_moe_coop_kernel.cuh; \
    python3 $P/patch_coop_rowclamp.py $Q/exl3_moe_coop_kernel.cuh; \
    python3 $P/patch_coop_noclamp.py $Q/exl3_moe_coop_kernel.cuh; \
    python3 $P/patch_coop_laneclamp.py $Q/exl3_moe_coop_kernel.cuh; \
    cd /tmp/exllamav3 && MAX_JOBS=${MAX_JOBS} python3 setup.py build_ext > /tmp/build_ext.log 2>&1 || { tail -40 /tmp/build_ext.log; exit 1; }; \
    find /tmp/exllamav3/build -name "exllamav3_ext*.so" -exec cp {} /tmp/exllamav3_ext.so \;

# ---------------------------------------------------------------------------------------------------------------
# Final image: GNmac 1.2.0+PR2 base -> TP3 -> mxfix -> fair -> opt1/opt2 -> opt3 -> A4NX ext-mix.
FROM ${BASE}
ARG SP=/usr/local/lib/python3.12/dist-packages
ARG MAX_JOBS
ENV TORCH_CUDA_ARCH_LIST=8.0

# 0. Copy GNmac base patches
COPY --from=src /src/gnmac/patches/ /opt/ds41-patches/

# 1. zebgop-ops/dsv41reap-pp overlay + kaka86mm patches
RUN --mount=type=bind,from=src,source=/src,target=/src set -eu; \
    O=/src/dsv41reap-pp/overlay; K=/src/kaka/patches; \
    cp -r $O/vllm/. ${SP}/vllm/; mkdir -p ${SP}/hybrid ${SP}/engram_ssd; \
    cp -r $O/hybrid/. ${SP}/hybrid/; cp -r $O/engram_ssd/. ${SP}/engram_ssd/; \
    bash ${SP}/hybrid/build.sh; \
    g++ -O2 -Wall -std=c++17 -shared -fPIC -pthread ${SP}/engram_ssd/row_store.cpp -o ${SP}/engram_ssd/librow_store.so; \
    python3 $K/pp_relay_img_ids.py ${SP}/vllm/models/deepseek_v4_1/nvidia/model.py; \
    python3 $K/engram_sm80_fp8.py ${SP}/vllm/models/deepseek_v4_1/common/engram.py; \
    python3 $K/moe_cand_key_fix.py ${SP}/vllm/v1/worker/gpu/model_runner.py; \
    python3 $K/patch_dspark_meta_cache.py ${SP}/hybrid/dspark_proposer.py

# 2. exllamav3 + vcruz305/vllm-exl3
RUN --mount=type=bind,from=src,source=/src,target=/src set -eu; \
    cp -n ${SP}/nvidia/cu13/include/*.h /usr/local/cuda/include/; \
    cp -r /src/exllamav3 /tmp/exllamav3; cd /tmp/exllamav3; MAX_JOBS=${MAX_JOBS} pip install --no-deps --no-build-isolation --no-cache-dir .; \
    cp -r /src/vllm-exl3 /tmp/vllm-exl3; \
    sed -i "s/^template <int, bool, int, int, int, bool>$/template <int, bool, int, int, int, bool, bool>/" /tmp/vllm-exl3/csrc/*.cu; \
    grep -q "int, int, int, bool, bool>" /tmp/vllm-exl3/csrc/p2b_batched.cu; \
    cd /tmp/vllm-exl3; EXL3_EXT_INCLUDE=/tmp/exllamav3/exllamav3/exllamav3_ext MAX_JOBS=${MAX_JOBS} pip install --no-deps --no-build-isolation --no-cache-dir .; \
    rm -rf /tmp/exllamav3 /tmp/vllm-exl3

# 3. TC-MoE base + hybrid checkpoint loading + cooperative exllamav3_ext
COPY --from=exl3ext /tmp/exllamav3_ext.so ${SP}/exllamav3_ext.cpython-312-x86_64-linux-gnu.so
COPY --from=exl3ext /tmp/exllamav3/exllamav3/exllamav3_ext/quant/exl3_moe_coop_kernel.cuh \
                    /tmp/exllamav3/exllamav3/exllamav3_ext/quant/exl3_moe_coop.cu \
                    /tmp/exllamav3/exllamav3/exllamav3_ext/quant/exl3_moe_coop.cuh \
                    ${SP}/exllamav3/exllamav3_ext/quant/
RUN --mount=type=bind,from=src,source=/src,target=/src set -eu; P=/opt/ds41-patches; \
    cp -r /src/tc-moe /opt/dsv41-tc-moe-src; cd /opt/dsv41-tc-moe-src; \
    python3 vllm_exl3/tc_moe/build_standalone.py --out /opt/dsv41-tc-moe --build-dir /tmp/tcbuild; \
    cp exl3_tc_hook.py /opt/dsv41-tc-moe/; rm -rf /tmp/tcbuild; \
    python3 $P/vllm-exl3/patch_tc_hook.py ${SP}/vllm_exl3/exl3.py; \
    python3 $P/patch_skip_file_experts_only.py ${SP}/vllm/model_executor/model_loader/weight_utils.py; \
    sed -i 's/_os.environ.get("DSV41_MODEL_DIR") or get_current_vllm_config/_os.environ.get("DSV41_ENGRAM_DIR") or _os.environ.get("DSV41_MODEL_DIR") or get_current_vllm_config/' ${SP}/vllm/models/deepseek_v4_1/common/engram.py; \
    grep -q DSV41_ENGRAM_DIR ${SP}/vllm/models/deepseek_v4_1/common/engram.py; \
    python3 $P/vllm-exl3/patch_prescan_aligned.py ${SP}/vllm_exl3/mixed_k_guard.py; \
    python3 $P/vllm-exl3/patch_prescan_offset.py ${SP}/vllm_exl3/exl3.py; \
    python3 $P/patch_attn_splitk.py ${SP}/vllm/v1/attention/ops/rocm_aiter_mla_sparse.py; \
    python3 $P/patch_row_store_overlap.py ${SP}/engram_ssd/row_store.cpp; \
    g++ -O2 -Wall -std=c++17 -shared -fPIC -pthread ${SP}/engram_ssd/row_store.cpp -o ${SP}/engram_ssd/librow_store.so; \
    python3 $P/patch_engram_async.py ${SP}/vllm/models/deepseek_v4_1/common/engram.py

# 4. GNmac 1.1.0 + 1.2.0 + PR#2 stack (decode kernels, FlashInfer IPC, DeepInfer-SM80, FP8w/wo_a CUDA, variants, dynk)
RUN --mount=type=bind,from=src,source=/src,target=/src set -eu; P=/opt/ds41-patches; \
    python3 $P/vllm-exl3/patch_exl3_coop_fastpath.py ${SP}/vllm_exl3/exl3.py; \
    python3 $P/patch_dspark_shard.py ${SP}/hybrid/dspark_proposer.py; \
    cp $P/dsv41_router_mm.py ${SP}/vllm/model_executor/layers/fused_moe/router/; \
    python3 $P/patch_router_mm.py ${SP}/vllm/model_executor/layers/fused_moe/router/gate_linear.py; \
    python3 $P/patch_greedy_argmax.py ${SP}/vllm/v1/worker/gpu_model_runner.py; \
    python3 $P/patch_share_t2r.py ${SP}/vllm/v1/worker/gpu_model_runner.py ${SP}/hybrid/dspark_proposer.py; \
    python3 $P/vllm-exl3/patch_exl3_coop_prep.py ${SP}/vllm_exl3/exl3.py; \
    python3 $P/patch_shared_rebalance.py ${SP}; \
    python3 $P/patch_mhc_fused.py ${SP}; \
    python3 $P/install_fipcie.py ${SP}/flashinfer /src/fipcie; \
    cd ${SP}; (patch -p1 -N < $P/deepinfer_sm80_attn.patch || true); \
    grep -q "_decode_e8m0_scales_bf16_triton" ${SP}/vllm/v1/attention/ops/rocm_aiter_mla_sparse.py; \
    rm -f ${SP}/vllm/v1/attention/ops/rocm_aiter_mla_sparse.py.rej ${SP}/vllm/v1/attention/ops/rocm_aiter_mla_sparse.py.orig; \
    patch -p1 -N < $P/deepinfer_sm80_rocm.patch; rm -f ${SP}/vllm/models/deepseek_v4_1/amd/rocm.py.orig; \
    python3 $P/patch_v32_wo_a.py ${SP} $P/dsv41_wo_a.py; \
    python3 $P/vllm-exl3/patch_exl3_ids_cast.py ${SP}; \
    python3 $P/patch_true_ring.py ${SP}/flashinfer; \
    python3 $P/patch_wo_a_free.py ${SP}; \
    python3 $P/patch_long_ctx_mem.py ${SP}; \
    python3 $P/patch_v38.py ${SP} $P/dsv41_fp8_gemv.py; \
    python3 $P/patch_greedy_ids.py ${SP}/vllm; \
    python3 $P/patch_dspark_sample_graph.py ${SP}/hybrid/dspark_proposer.py; \
    cp $P/dsv41_markov.py ${SP}/hybrid/dsv41_markov.py; \
    python3 $P/patch_dspark_markov_fused.py ${SP}/hybrid/dspark_proposer.py; \
    for e in dsv41_fp8w dsv41_woa; do \
      cp -r $P/$e /tmp/$e; cd /tmp/$e; MAX_JOBS=${MAX_JOBS} python3 setup.py build_ext > /tmp/$e.log 2>&1 || { tail -40 /tmp/$e.log; exit 1; }; \
      find /tmp/$e/build -name "${e}_ext*.so" -exec cp {} ${SP}/ \;; cd /; rm -rf /tmp/$e; \
    done; \
    python3 $P/patch_fp8_gemv_cuda.py ${SP}; \
    python3 $P/patch_wo_a_cuda.py ${SP}; \
    python3 $P/patch_gate_first.py ${SP}; \
    python3 $P/patch_attn_cfg.py ${SP}/vllm/v1/attention/ops/rocm_aiter_mla_sparse.py; \
    python3 $P/patch_mid_table.py ${SP}; \
    python3 $P/dsv41_variants/patch_variants.py ${SP}/vllm $P/dsv41_variants; \
    python3 $P/tc_moe_try/build_try.py --out /opt/dsv41-tc-moe --build-dir /tmp/trybuild; \
    python3 $P/tc_moe_v2try/build_v2try.py --out /opt/dsv41-tc-moe --build-dir /tmp/v2trybuild; \
    rm -rf /tmp/trybuild /tmp/v2trybuild; \
    cp -r $P/tc_moe_try /opt/dsv41-tc-moe-src/moe_prefill_try; cp -r $P/tc_moe_v2try /opt/dsv41-tc-moe-src/moe_v2_try; \
    cp $P/dsv41_dynk.py ${SP}/hybrid/dsv41_dynk.py; \
    python3 $P/patch_dynk.py

# 5. Three-card Tensor Parallel (TP3) ports: head/vocab/drafter padding, 3-rank IPC/CE all-reduce,
#    mixed EXL3 + native MXFP4 source_expert_layers, and TP3 I=768 TC-MoE fallback kernels
COPY patches/tp3/ /opt/gnmac-tp3/
RUN set -eu; T=/opt/gnmac-tp3; \
    python3 $T/ar3/patch_ar3.py ${SP}/flashinfer ${SP}/vllm --check; \
    python3 $T/ar3/patch_ar3.py ${SP}/flashinfer ${SP}/vllm; \
    python3 $T/patch_tp3_pad.py ${SP} --check; \
    python3 $T/patch_tp3_pad.py ${SP}; \
    python3 $T/ce3/patch_ce_ring3.py ${SP}/vllm/dsv41_variants_d/dsv41_ce_ring.py --check; \
    python3 $T/ce3/patch_ce_ring3.py ${SP}/vllm/dsv41_variants_d/dsv41_ce_ring.py; \
    python3 $T/splitk/patch_splitk_bh.py ${SP}/vllm/v1/attention/ops/rocm_aiter_mla_sparse.py --check; \
    python3 $T/splitk/patch_splitk_bh.py ${SP}/vllm/v1/attention/ops/rocm_aiter_mla_sparse.py; \
    python3 $T/custom-pack/patch_exl3_proj_bits.py --check ${SP}/vllm_exl3; \
    python3 $T/custom-pack/patch_exl3_proj_bits.py ${SP}/vllm_exl3; \
    python3 $T/custom-pack/patch_exl3_source_layers.py --check ${SP}/vllm_exl3/exl3.py; \
    python3 $T/custom-pack/patch_exl3_source_layers.py ${SP}/vllm_exl3/exl3.py; \
    cd /opt/dsv41-tc-moe-src; \
    python3 $T/tc768/patch_tc768.py moe_v2_try/moe_v2_try.cu moe_prefill_try/moe_prefill_try.cu /opt/dsv41-tc-moe/exl3_tc_hook.py --check; \
    python3 $T/tc768/patch_tc768.py moe_v2_try/moe_v2_try.cu moe_prefill_try/moe_prefill_try.cu /opt/dsv41-tc-moe/exl3_tc_hook.py; \
    MAX_JOBS=${MAX_JOBS} python3 moe_v2_try/build_v2try.py --out /opt/dsv41-tc-moe --build-dir /tmp/b2; \
    MAX_JOBS=${MAX_JOBS} python3 moe_prefill_try/build_try.py --out /opt/dsv41-tc-moe --build-dir /tmp/b1; \
    rm -rf /tmp/b1 /tmp/b2; \
    python3 $T/cfgpad/patch_cfg_pad.py ${SP}; \
    bash $T/fixes/apply_fixes.sh ${SP}; \
    python3 $T/qpad/patch_q_pad.py ${SP} --check; \
    python3 $T/qpad/patch_q_pad.py ${SP}; \
    python3 $T/tcwarm/patch_tc_warm768.py /opt/dsv41-tc-moe/exl3_tc_hook.py --check; \
    python3 $T/tcwarm/patch_tc_warm768.py /opt/dsv41-tc-moe/exl3_tc_hook.py

# 6. Deterministic MXFP4 Marlin MoE kernel (DSV41_MXFP4_DET=1, data-parallel -DMXFIX_DP, compiled from source)
COPY patches/mxfix/ /opt/mxfix/
RUN set -eu; \
    MAX_JOBS=${MAX_JOBS} python3 /opt/mxfix/build.py --out /opt/mxfix --build-dir /tmp/mxfix-build; \
    rm -rf /tmp/mxfix-build /opt/mxfix/src; \
    python3 /opt/mxfix/patch_custom_ops.py ${SP}/vllm/_custom_ops.py; \
    python3 -m py_compile /opt/mxfix/mxfix_op.py ${SP}/vllm/_custom_ops.py

# 7. Fair prefill/decode scheduler (DSV41_FAIR=1)
COPY patches/fair/ /opt/dsv41-fair/
RUN set -eu; \
    python3 /opt/dsv41-fair/patch_fair_sched.py ${SP}/vllm/v1/core/sched/scheduler.py; \
    cp /opt/dsv41-fair/dsv41_fair.py ${SP}/vllm/v1/core/sched/dsv41_fair.py; \
    python3 -m py_compile ${SP}/vllm/v1/core/sched/scheduler.py ${SP}/vllm/v1/core/sched/dsv41_fair.py

# 8. TP3 audit optimizations (opt1), TP3 DYNK calibration (opt2), and optional loadfast (default off)
COPY patches/opt1/ /opt/ds41-opt/
RUN set -eu; \
    mkdir -p /opt/dsv41-loadfast; cp -r /opt/ds41-opt/loadfast/. /opt/dsv41-loadfast/; \
    python3 /opt/dsv41-loadfast/patch_loadfast.py ${SP} --check; \
    python3 /opt/dsv41-loadfast/patch_loadfast.py ${SP}; \
    python3 /opt/ds41-opt/patch_opt1.py ${SP} /opt/dsv41-tc-moe/exl3_tc_hook.py --check; \
    python3 /opt/ds41-opt/patch_opt1.py ${SP} /opt/dsv41-tc-moe/exl3_tc_hook.py; \
    python3 /opt/ds41-opt/patch_opt2_dynk.py ${SP}/hybrid/dsv41_dynk.py --check; \
    python3 /opt/ds41-opt/patch_opt2_dynk.py ${SP}/hybrid/dsv41_dynk.py; \
    python3 -m py_compile ${SP}/vllm_exl3/exl3.py ${SP}/vllm_exl3/dsv41_loadfast.py ${SP}/hybrid/dsv41_dynk.py

# 9. Vision host offload (VLLM_DSV41_OFFLOAD_VISION_EMBED=1) + MXFP4 fast decode (DSV41_MXFP4_FAST_DECODE=1)
COPY patches/opt3/ /opt/dsv41-opt3/
RUN set -eu; \
    mkdir -p /opt/dsv41-mxfp4-fast; \
    cp /opt/dsv41-opt3/mxfp4fast/dsv41_mxfp4_fast.py /opt/dsv41-mxfp4-fast/; \
    MAX_JOBS=${MAX_JOBS} python3 /opt/dsv41-opt3/mxfp4fast/build.py --out /opt/dsv41-mxfp4-fast --build-dir /tmp/mxfp4fast-build; \
    rm -rf /tmp/mxfp4fast-build; \
    python3 /opt/dsv41-opt3/vision/patch_vision_offload.py ${SP} --check; \
    python3 /opt/dsv41-opt3/vision/patch_vision_offload.py ${SP}; \
    python3 /opt/dsv41-opt3/mxfp4fast/patch_mxfp4_fast_decode.py ${SP} --check; \
    python3 /opt/dsv41-opt3/mxfp4fast/patch_mxfp4_fast_decode.py ${SP}; \
    python3 -m py_compile ${SP}/vllm/models/deepseek_v4_1/common/vision_offload.py \
      ${SP}/vllm/models/deepseek_v4_1/nvidia/vl_model.py ${SP}/vllm/v1/worker/gpu_model_runner.py \
      ${SP}/vllm/model_executor/layers/fused_moe/experts/marlin_moe.py \
      ${SP}/vllm/model_executor/layers/quantization/mxfp4.py /opt/dsv41-mxfp4-fast/dsv41_mxfp4_fast.py

# 10. A4NX (codebook 4, keys 133/134/229) + FITQ 1.0 SyAv (codebook 5, keys 261/262/357) INT8 TC MoE kernels for sm_80 TP3
COPY patches/a4nx/ /opt/a4nx-ds41/
RUN set -eu; \
    python3 /opt/a4nx-ds41/patch_moe_prefill_fitq.py /opt/a4nx-ds41/csrc/moe_prefill.cu /opt/a4nx-ds41/csrc/moe_prefill.cu; \
    MAX_JOBS=${MAX_JOBS} python3 /opt/a4nx-ds41/build_a4nx.py --out /opt/a4nx-ds41/lib --build-dir /tmp/a4nx-build; \
    rm -rf /tmp/a4nx-build; \
    python3 /opt/a4nx-ds41/patch_exl3_a4nx.py ${SP}/vllm_exl3/exl3.py; \
    python3 /opt/a4nx-ds41/patch_exl3_fitq.py ${SP}/vllm_exl3/exl3.py; \
    grep -q '1179210833' ${SP}/vllm_exl3/exl3.py; \
    grep -q '(48, 48, 48): 262' /opt/a4nx-ds41/a4nx_hook.py; \
    grep -q '(40, 40, 48): 357' /opt/a4nx-ds41/a4nx_hook.py; \
    python3 -m py_compile /opt/a4nx-ds41/a4nx_hook.py /opt/a4nx-ds41/det_align.py ${SP}/vllm_exl3/exl3.py; \
    mkdir -p /tmp/cudastub && ln -sf /usr/local/cuda/lib64/stubs/libcuda.so /tmp/cudastub/libcuda.so.1; \
    LD_LIBRARY_PATH=/tmp/cudastub:${LD_LIBRARY_PATH:-} CUDA_VISIBLE_DEVICES= python3 -c \
      "import torch; \
       torch.ops.load_library('/opt/a4nx-ds41/lib/_a4nx_ds41_C.so'); \
       torch.ops.load_library('/opt/dsv41-mxfp4-fast/_dsv41_mxfp4_fast_C.abi3.so'); \
       torch.ops.load_library('/opt/mxfix/_mxfix_C.so'); \
       print('ALL 3 CUSTOM CUDA EXTENSIONS (A4NX+FITQ, MXFP4-FAST, MXFIX) LOADED OK')"; \
    rm -rf /tmp/cudastub
