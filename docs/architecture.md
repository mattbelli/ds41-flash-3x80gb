# Architecture & Engineering Notes (`ds41-flash-3x80gb`, v5)

This document explains each engineering layer of the **v5** standalone engine (`vllm` `0.35.0` V2 model runner + `kprinssu/vllm-170hx` + Morrowmake `vllm-sm80` + our compiled `csrc_ext/` CUDA kernels and `overlay/` TP3 pillars), featuring the standalone **FITQ 1.0 ABI v2** extension (`_fitq_sm80_C.so`, zero A4NX runtime) alongside deterministic MXFP4, FP8 dense GEMV, TP3 asymmetric PCIe all-reduce, and fixed DSpark adaptive depth.

## 1. Engine Base: Modern vLLM V2 + `vllm-sm80` (Replacing Legacy V1 `patches/`)

v1–v3 ran on vLLM's legacy V1 model runner (`VLLM_USE_V2_MODEL_RUNNER=0`) with a 10-stage monkey-patch tree over `vcruz305/vllm-exl3`. **v4** rebases cleanly onto:

- **`kprinssu/vllm-170hx` (`e08c147b9`, vLLM `0.35.0` V2 runner):** `FULL_DECODE_ONLY` CUDA graphs (`[1,2,3,4,5,6,8,12,16,18,20,24]`), `--async-scheduling`, BF16 compressed MLA KV (`--kv-cache-dtype auto`), and native V2 CPU RAM KV offloading (`--kv-offloading-backend native --kv-offloading-size <GiB>`).
- **Morrowmake `vllm-sm80` (`8b9ac040c`):** native `sm_80` plugin with compiled `_exl3_C` and `_ampere_marlin_C`, fused DS4.1 attention decode/pipeline (`sm80_attn_fused.py`, `sm80_attn_pipeline.py`), fast FP32 mHC (`sm80_mhc_fast.py` + `sm80_mhc_side.py`), fast 8-way BF16 split-K Triton router (`sm80_fast_router.py`, ~6.4 µs, saving ~160 MiB/card in BF16 gate storage), early Engram gather with SSD row cache (`VLLM_ENGRAM_PLACEMENT=ssd`, `1.0 GiB` row cache), and sharded greedy target argmax (`VLLM_SM80_SHARD_ARGMAX=1`).
- **Permissive licensing:** moving off `vcruz305/vllm-exl3` eliminates all `AGPL-3.0-only` code from the container image (100% Apache-2.0 / MIT).

## 2. TP3 Sharding & Asymmetric PCIe All-Reduce (`overlay/vllm_sm80/distributed/`)

DeepSeek-V4.1-Flash has 64 attention heads across 8 output groups, a 129,280-token vocabulary, and 128 routed experts on the DSpark drafter — none of which divide evenly by 3. Instead of falling back to Pipeline Parallelism (which leaves 2 of 3 cards idle during single-user decode), our TP3 layer solves all four blockers inside V2:

- **Attention head & group padding (`DSV41_TP_PAD_GROUPS=9`, `sm80_tp_pad.py`):** pads 64 heads / 8 groups → **72 heads / 9 groups** (`24` per rank; virtual group 8 duplicates group 7 with zeroed `wo_b` columns so numerics are exact).
- **Vocab & drafter expert padding (`DSV41_VOCAB_PAD=1`):** pads vocab `129,280 → 129,408` (`lcm(64, 3)`) and shards the DSpark drafter's 128 experts across 3 ranks cleanly.
- **Cut-through 3-rank neighbor ring + `CeRing(3)` all-reduce (`VLLM_SM80_ALLREDUCE=1`, `VLLM_SM80_FLAGS_TP3_RING=1`, `VLLM_SM80_ALLREDUCE_ROUND_ONCE=1`, `VLLM_SM80_PREFILL_REDUCE_OVERLAP=1`):**
  - Small/medium decode messages (`≤ 512 KB`, including single-rounding `wo_b` partials with exact FP32 hop-1) run over a custom cut-through 3-rank neighbor ring (`FlagsAllreduce<3>`) with zero 2-to-1 PCIe incast into an asymmetric x4 slot.
  - Large prefill tensors (`≥ 2.6 MB`) use copy-engine ring all-reduce (`CeRing(3)`) overlapped with MoE compute, driving 50K cold prefill from **`1,799 tok/s` (v3 Gen3) → `3,325 tok/s` (v4 Gen3) → `4,318 tok/s` (v4 Gen4)**.
  - Thresholds live in [`profiles/a100-tp3-serv-tuning.toml`](../profiles/a100-tp3-serv-tuning.toml) (bind-mounted read-only by `serve.sh` so they can be tuned without rebuilding).
  - Setting `P2P=0` in `.env` sets `VLLM_CUSTOM_ALLREDUCE_PCIE_P2P=0` + `NCCL_P2P_DISABLE=1`, cleanly falling back to non-P2P NCCL.

## 3. Standalone FITQ 1.0 Extension (`csrc_ext/fitq/`) & All-Tensor-Core Weight Pack

Every routed-expert layer runs on Tensor Cores (**0 `mul1` layers**). In **v5**, `csrc_ext/a4nx/` and `a4nx_fitq.py` (legacy A4NX codebook 4) are removed completely and replaced by a standalone **`_fitq_sm80_C.so`** extension (ABI v2) paired with `overlay/vllm_sm80/kernels/fitq/` (`spec.py`, `container.py`, `moe.py`):

- **Full FITQ 1.0 spec coverage:** supports all 7 FITQ 1.0 codes (**`t2`, `t2p5`, `t3`, `t3p5`, `t4`, `t5`, `t6`**) plus mixed gate/up vs down projections, all 4 input Hadamard sizes (**`rot_in ∈ {128, 256, 512, 1024}`**, `rot_out=128`), and served shapes `hidden=5120`, `intermediate ∈ {512, 640, 768}`.
- **Exact FP32→INT8 quantization (`FORMAT.md §9.2`):** drops legacy A4NX's `split_sum` FP16+FP16 round-trip in favor of exact FP32→INT8 activation quantization (`FITQ_ACT=i8`, default; optional per-128-block prefill mode `FITQ_ACT=i8b`).
- **Workspace reduction (`552.4 → 250.0 MiB` at `I=768`):** overlap-safe `WorkspacePlan` shrinks prefill scratch (`FITQ_PREFILL_ROWS=2048`) to `246.8 MiB` (`I=512`), `248.5 MiB` (`I=640`), and **`250.0 MiB` (`I=768`)** — reclaiming **`302.4 MiB/card`** directly for KV cache.
- **Shared `gate_up` `suh` deduplication (`FITQ_DEDUP_SUH=1`, default):** at load time `moe.py` checks whether all 384 experts' `gate` (`w1`) and `up` (`w3`) `suh` vectors (`[5120]` FP16) are bitwise-identical. When true, it replaces all `768` copies with one shared vector (**`-7.49 MiB/layer`** freed) and skips duplicate `gate`/`up` operand rotation/staging (bit-exact `max_diff=0.0` across 300/300 synthetic configs and real shards; up to `1.14×` faster at `rows=2048`).
- **Zero-spill `sm_80` IMMA build gate:** `csrc_ext/verify_ext.py` asserts at Docker build time that no legacy `_a4nx_ds41_C.so` or `/opt/a4nx-ds41` symlink exists, ABI is `2`, workspace is within bounds, and all **`126/126` `i8` GEMM kernels** (`≤ 128` regs) + **`26/26` core kernels** compile with **0 spill bytes** (by dropping redundant copy-wave index registers for compile-time-known waves and hoisting epilogue `rsum`/`u_scale` once per row across `TPW=2` in `fitq_gemm.cuh`).
- **Container & shard compatibility:** canonical `.fitq` markers and legacy `.a4nx` marker tensor suffixes (used by existing 1017 HF shards) are both accepted strictly when the `I32` marker equals `0x46495451` (`"FITQ"`); A4NX codebook 4 (`0x83DCD12D`) raises an error. [`tools/import_fitq_shards.py`](../tools/import_fitq_shards.py) exports per-layer safetensors shards directly from any local or HTTP(S) `.fitq` v1 container using HTTP Range requests and SHA-256 verification.

On the default 1017 **`hyb6mx-14t3`** 3× 80 GB checkpoint, routed experts are allocated across the 40 layers by measured 6-round KL sensitivity:

1. **6 Native MXFP4 layers (`L9, 24, 25, 26, 28, 29`):** exact original `E2M1 + E8M0` weights (`4.25 bpw`, zero re-quantization loss). `L09` acts as an early-layer prose anchor across 30 downstream residual layers, while moving `L35` to FITQ `t3` had zero prose cost (`−0.00003` KL) and freed `1.96 GiB` for higher-impact `t3` upgrades.
2. **14 Uniform FITQ 1.0 `SyAv` `t3` (`3.0 bpw`) layers (`L21, 22, 23, 27, 30–39`):** full `3.0 bpw` (`kS=12`, `keep=128`) across `w1`, `w3`, and `w2` (`rot_in=128`).
3. **20 Split-projection FITQ 1.0 `SyAv` `t2p5dt3` (`2.5d3.0`) layers (`L0–8, 10–20`):** `2.5 bpw` (`t2p5`, `kS=10`, `keep=512`) on gate/up (`w1`/`w3`), **`3.0 bpw` (`t3`, `kS=12`, `keep=128`) on down (`w2`)** (`2.67 bpw` effective, `rot_in=128`).

## 4. Deterministic MXFP4, 1.004 B/param FP8 Dense GEMV & Vision Host Offload

- **Deterministic MXFP4 Marlin (`DSV41_MXFP4_DET=1`, `csrc_ext/mxfix/`):** compiles upstream `c62590e0` `moe_wna16_marlin_gemm` with `-DMXFIX_DP` to force one threadblock per output tile across the full K range, eliminating stream-K reduction nondeterminism (`0` differing outputs across 20/20 runs and `+0.000000` KL repeat diff).
- **Fast deterministic MXFP4 decode (`DSV41_MXFP4_FAST_DECODE=1`, `csrc_ext/mxfp4fast/`):** weight-streaming `sm_80` decode GEMM + ksum for TP3 (`N_LOCAL=768`) and TP4 (`N_LOCAL=576`) consuming Marlin-packed weights in place (`M ≤ 32`, `0` local/spill memory enforced by `verify_ext.py`), handing `M > 32` back to deterministic Marlin. In v5, `out.zero_()` for masked `VLLM_DSPARK_ADAPTIVE_DEPTH` rows runs **after** `experts.activation(...)` because `act_in` aliases `out` on `cache13`.
- **1.004 B/param FP8 GEMV dense linear (`VLLM_DSV41_MXFP8_LINEAR_MODE=fp8_gemv`):** stores all 210 dense MXFP8 layers as strictly `1.000 B/param` packed FP8 + `0.0039 B/param` block-32 scale factors (`DSV41_FP8W_DUAL_BYTES=0`). Decode (`M ≤ 24`) runs `mxfp8_gemv` at peak HBM bandwidth; prefill (`M > 24`) dequants into a transient `≤ 32 MiB` BF16 scratch for cuBLAS BF16 GEMM, keeping total weights at **`72.0 GiB/card`**.
- **Vision + Aligner pinned host offload (`VLLM_DSV41_OFFLOAD_VISION_EMBED=1`, `sm80_vision_offload.py`):** keeps the `0.767 GiB` vision tower + `0.137 GiB` aligner (`0.904 GiB` total) in pinned host RAM (`0 B` GPU VRAM at rest), uploading on demand for image requests.

## 5. DSpark Adaptive Depth (`K=5`), `cap_drafts` Fix & Gen4 Calibration

DeepSeek's shipped DSpark drafter is non-causal and trained at `dspark_block_size=5` (`SPEC_TOKENS=5`; testing `SPEC_TOKENS=7` degraded both 1u and 4u throughput because positions 6–7 only accept `3.5%` / `0.9%`).

- **Row-masked adaptive depth (`VLLM_DSPARK_ADAPTIVE_DEPTH=/opt/vllm-ampere-next/profiles/a100-tp3-dspark-depth-policy.json`):** scores the 5 draft positions from draft-logit features (`bias`, `logit_conf`, `logit_top1`) and masks unlikely tail verify rows so routed MoE skips wasted experts at `b ≥ 2` and dead tail positions at `b = 1` — compatible with `FULL_DECODE_ONLY` CUDA graphs and `VLLM_SM80_SHARD_ARGMAX=1`.
- **Correctness fix (`cap_drafts` + `RejectionSampler` `invalid_drafts`):** our overlay wires `invalid_drafts = sm80.cap_drafts(input_batch.logits_indices, None)` in `GPUModelRunner.execute_model` and masks `draft_sampled` with `-1` strictly for `rejection_sample` / `trace_replay_state` (preserving real `draft_sampled` for sampling params), while fixing `RowMaskConfidenceMixin._sample_logits` to accept the 5-argument upstream `bias` signature. Without `cap_drafts`, masked verify rows (whose routed MoE experts were skipped) could be accepted and committed into KV/prefix cache, corrupting multi-turn and `temp=1.0` sessions.
- **Gen4-calibrated cost curve (`profiles/a100-tp3-dspark-depth-policy.json`):** anchored to measured Gen4 `S8030GM2NE` step times (`1u`: `14.55–15.00 ms`, `0.09 ms/row` slope; `4u`: `22.20–24.20 ms` batch step; `tau` for `b=2..4`). Avoids over-trimming `temp=1.0` prose/agent drafts at `b=1` (`+15.0%` `temp=1.0` prose and `+10.3%` `temp=1.0` agent vs the older Gen3 curve, and `205.2 tok/s` `labbench-1u` prose vs `194.8` before!) while keeping `b ≥ 2` tail-draft savings (`808.8 tok/s` `4u` structured).

## 6. Fair Prefill/Decode Chunking & Optional CPU KV Offload

- **Fair scheduler (`DSV41_FAIR=1`, `DSV41_FAIR_CHUNK=1024`, `DSV41_FAIR_MAX_PARTIAL_PREFILLS=2`, `VLLM_FAIR_PREFILL_SHORT_BYPASS=1`):** interleaves decode steps with 1024-token prefill chunks (raised from `256` in v5 to avoid throttling prefill throughput) while bypassing chunking for short prompts, compatible with V2 `OffloadingConnector`.
- **Optional CPU RAM KV tiering (`KV_OFFLOAD_GB` in `.env`):** setting `KV_OFFLOAD_GB=32` (recommended on 128 GB+ RAM hosts) enables vLLM V2's native `--kv-offloading-backend native --kv-offloading-size 32`, extending the BF16 GPU KV cache with ~10M tokens of pinned host-RAM prefix cache. In v5, `overlay/vllm/v1/kv_offload/cpu/worker.py` caps `cudaHostRegister` chunks at `256 MiB` and serializes startup pinning across local TP ranks via `/dev/shm/.vllm_kv_pin.lock` to avoid `nvidia-open` `os_lock_user_pages` contention on shared tmpfs regions.
