# Architecture & Engineering Notes (`ds41-flash-3x80gb`)

This document explains each engineering layer stacked on top of `GNmac-lab/deepseek-v41-flash-1017-cmp170hx` (`cad5cc6`) to reach **KL 0.0378** and **375 / 284 / 189 tok/s** (1u MIA) in **TP3** on three 80 GB CMP 170HX cards.

## 1. Why TP3 on 3× 80 GB (and how 3-way sharding works)

DeepSeek-V4.1-Flash has 64 attention heads across 8 output groups, a 129,280-token vocabulary, and 128 routed experts on the DSpark drafter — none of which divide evenly by 3. Instead of falling back to Pipeline Parallelism (which leaves 2 of 3 cards idle during single-user decode), our `patches/tp3/` layer solves all four TP3 blockers cleanly:

- **Attention head & group padding (`dsv41_tp_pad.py`, `cfgpad/`, `qpad/`):** pads 64 heads / 8 groups → **72 heads / 9 groups** (`24` per rank; virtual group 8 copies group 7 with zeroed `wo_b` columns so numerics are exact), and pads `q` heads `24 → 32` for the compiled fused insert kernel.
- **Vocab & drafter expert padding (`vocab/`, `experts/`):** pads vocab to `lcm(64, 3)` (`129,280 → 129,408`) and shards the DSpark drafter's 128 experts across 3 ranks cleanly without EP.
- **3-rank PCIe IPC true-ring all-reduce (`ar3/`):** adds 3-rank kernels (`DSV41_TP3_IPC=1`) to FlashInfer's PCIe IPC all-reduce. Measured on our host (2× Gen3 x16 + 1× Gen3 x4): `9.72 µs` (1 row), `21.63 µs` (4 rows), `29.14 µs` (6 rows) — **3×–4× faster than 3-rank NCCL** (`37–83 µs`).
- **3-rank copy-engine owner-sum (`ce3/`, `opt1/`):** overlaps prefill TP all-reduces with compute (`DSV41_CE3=1`, `DSV41_CE_MEDIUM=1`, `DSV41_SPLIT_MIN_ROWS=256`).

## 2. All-Tensor-Core Mixed Weight Pack (`r1-all-tc`)

Rather than quantizing all 40 layers uniformly (which either wastes VRAM on insensitive layers or crushes KL on sensitive middle layers), we allocated our ~214 GiB GPU weight budget by measured layer sensitivity:

1. **7 Native MXFP4 layers (`L9, 24, 25, 26, 28, 29, 35`):** exact original `E2M1 + E8M0` weights (`4.25 bpw`, zero re-quantization loss). Earlier pilots showed layers 25–26 alone were worth `−0.0033 KL`; expanding to the top 7 sensitive layers dropped full-model KL to **`0.0378`** (prose KL `0.0936`).
2. **6 Uniform A4NX `3.0` layers (`L22, 27, 36, 37, 38, 39`):** full `3.0 bpw` across `w1`, `w3`, and `w2` (`key 134`).
3. **27 Split-projection A4NX `2.5d3.0` layers (`L0–8, 10–21, 23, 30–34`):** `2.5 bpw` on gate (`w1`) and up (`w3`), **`3.0 bpw` on down (`w2`)** (`2.67 bpw` effective).
   - **Why split-projection works so well:** in SwiGLU MoE experts, the down projection (`w2`, shape `2304 × 5120`) directly writes into the residual stream and dominates whole-expert output error. Giving `w2` the extra half-bit cuts Layer 2 down-projection error by ~25% (`0.159 → 0.119`) and whole-expert error from `0.197 → 0.167` for only `+0.17 bpw`.
   - **Zero new GEMMs (`patches/a4nx/`, key `229`):** `Family<5120, 768, 5, 10, 64|8, 4, 6>` adds an optional `DownBitsX2` template parameter to Alex Brandes's `moe_prefill.cu`. Gate/up run the existing 2.5 bpw INT8 Tensor Core GEMM; down runs the existing 3.0 bpw GEMM. All 20 new kernels compile for `sm_80` with **0 spill bytes**.

## 3. Deterministic & Fast MXFP4 (`mxfix/` + `opt3/mxfp4fast/`)

Putting 7 routed layers (plus the 3 DSpark drafter layers) on native MXFP4 exposed two issues in upstream vLLM Marlin that we fixed cleanly:

- **Run-to-run nondeterminism (`DSV41_MXFP4_DET=1`, `patches/mxfix/`):** upstream vLLM's `moe_wna16_marlin_gemm` splits a tile's K dimension across 2–4 threadblocks ("two-tile stream-K") and reduces partial sums in a scheduling-dependent order, flipping ~40–50 top-1 tokens per 13,753 positions at `M > 24`. Compiling the upstream `c62590e0` kernel with `-DMXFIX_DP` forces one threadblock per output tile across the full K range: **0 differing outputs across 20/20 runs at every batch size** and `0.000000` KL repeat diff, at equal or slightly better latency.
- **Fast MXFP4 decode (`DSV41_MXFP4_FAST_DECODE=1`, `patches/opt3/mxfp4fast/`):** ports Morrowmake's weight-streaming `mxfp4_decode_v2.cu` for TP3 shapes (`K=5120, N=1536` and `K=768, N=5120`, 70 `sm_80` kernels, 0 spill bytes). Consumes vLLM's existing Marlin-packed MXFP4 weights in place (zero VRAM duplication) for `M ≤ 32`, is deterministic by construction, and hands `M > 32` back to deterministic Marlin.

## 4. Vision Host Offload (`VLLM_DSV41_OFFLOAD_VISION_EMBED=1`)

Keeping the BF16 vision tower and aligner on all 3 GPUs consumes `0.904 GiB` per card even on pure-text workloads. `patches/opt3/vision/` packs the vision weights into a single pinned host buffer (`0 B` GPU VRAM at rest), keeps text-only token embedding inside the decode CUDA graph, and uploads/releases the vision tower automatically around multimodal image requests (`0.42 s` end-to-end on our smoke test). That `0.904 GiB`/card directly enables fitting 7 native MXFP4 layers alongside a **1.34M-token KV pool (`2.56×` at 524K context)**.

## 5. Fair Prefill/Decode Scheduler (`DSV41_FAIR=1`)

Long 50K prefills otherwise stall concurrent interactive decodes for seconds. `patches/fair/` (`DSV41_FAIR_DECODE_SHARE=0.5`, `DSV41_FAIR_CHUNK=256`, `DSV41_FAIR_MAX_DECODE_STEPS=128`) interleaves decode steps with 256-token prefill chunks while `opt1` separates solo vs contended prefill EWMA estimates and lowers `DSV41_SPLIT_MIN_ROWS=256` so 256-token chunks still overlap CE3 all-reduces with MoE compute. Result: a single active user still decodes at **`110.7 tok/s`** (max pause `0.28 s`) while a cold 50K prompt prefills concurrently at `658 tok/s`.

## 6. Why `SPEC_TOKENS=5` (and not `7`)

We built and tested a `SPEC_TOKENS=7` + generalized confidence gate + `dynk v2` branch (`tp3-opt5`). Because DeepSeek's shipped DSpark drafter is non-causal and trained at `dspark_block_size=5`, positions 6 and 7 had only `3.5%` and `0.9%` acceptance, 1-user structured decode dropped `375 → 351 tok/s`, and 4-user decode dropped `645 → 617 tok/s`. `SPEC_TOKENS=5` with `DSV41_DYNK=accept:3,5` remains the optimal configuration.
