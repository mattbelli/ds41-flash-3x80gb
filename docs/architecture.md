# Architecture & Engineering Notes (`ds41-flash-3x80gb`)

This document explains each engineering layer stacked on top of `GNmac-lab/deepseek-v41-flash-1017-cmp170hx` (`cad5cc6`) to reach **KL 0.0307** (`-5.5%` vs v2 `r1-fitq33`, `-18.7%` vs v1 A4NX), **HumanEval `96.95%` (`159/164`)**, and **375 / 280 / 184 tok/s** (1u MIA) in **TP3** on three 80 GB CMP 170HX cards.

## 1. Why TP3 on 3× 80 GB (and how 3-way sharding works)

DeepSeek-V4.1-Flash has 64 attention heads across 8 output groups, a 129,280-token vocabulary, and 128 routed experts on the DSpark drafter — none of which divide evenly by 3. Instead of falling back to Pipeline Parallelism (which leaves 2 of 3 cards idle during single-user decode), our `patches/tp3/` layer solves all four TP3 blockers cleanly:

- **Attention head & group padding (`dsv41_tp_pad.py`, `cfgpad/`, `qpad/`):** pads 64 heads / 8 groups → **72 heads / 9 groups** (`24` per rank; virtual group 8 copies group 7 with zeroed `wo_b` columns so numerics are exact), and pads `q` heads `24 → 32` for the compiled fused insert kernel.
- **Vocab & drafter expert padding (`vocab/`, `experts/`):** pads vocab to `lcm(64, 3)` (`129,280 → 129,408`) and shards the DSpark drafter's 128 experts across 3 ranks cleanly without EP.
- **3-rank PCIe IPC true-ring all-reduce (`ar3/`):** adds 3-rank kernels (`DSV41_TP3_IPC=1`) to FlashInfer's PCIe IPC all-reduce. Measured on our host while it ran the PCIe **Gen3** board (2× Gen3 x16 + 1× Gen3 x4, 2026-12): `9.72 µs` (1 row), `21.63 µs` (4 rows), `29.14 µs` (6 rows) — **3×–4× faster than 3-rank NCCL** (`37–83 µs`). *(The host is now on PCIe Gen4 — see `docs/benchmarks.md` §2 for the link-upgrade deltas; these `ar3` figures have not been re-measured on Gen4.)*
- **3-rank copy-engine owner-sum (`ce3/`, `opt1/`):** overlaps prefill TP all-reduces with compute (`DSV41_CE3=1`, `DSV41_CE_MEDIUM=1`, `DSV41_SPLIT_MIN_ROWS=256`).

## 2. All-Tensor-Core Mixed Weight Pack (v3 `hyb6mx-14t3`, v2 `r1-fitq33`, & v1 A4NX Compatible)

Rather than quantizing all 40 layers uniformly (which either wastes VRAM on insensitive layers or hurts prose KL on key middle/early anchor layers), we allocated our ~216 GiB GPU weight budget by measured end-to-end KL shootout sensitivity:

1. **6 Native MXFP4 layers (`L9, 24, 25, 26, 28, 29`):** exact original `E2M1 + E8M0` weights (`4.25 bpw`, zero re-quantization loss). Our 6-round shootout showed `L09` acts as an early-layer prose anchor (moving `L09` out of MXFP4 cost `+0.0014` prose KL across 30 downstream residual layers), while `L35` could move to FITQ `t3` at zero prose cost (`−0.00003` KL), freeing `1.96 GiB` for higher-impact `t3` upgrades.
2. **14 Uniform FITQ 1.0 `SyAv` `t3` (`3.0 bpw`) layers (`L21, 22, 23, 27, 30–39`):** full `3.0 bpw` (`kS=12`, `keep=128`) across `w1`, `w3`, and `w2` (`key 262`, `Codebook=5`). Upgrading `L21, L23, L30–35` from `2.5d3.0`/MXFP4 into `t3` cut full-model KL from `0.0325 → 0.0307` (`−0.0039` on prose alone) and raised HumanEval to `159/164` (`96.95%`), while landing cleanly on **`1,049,935` KV tokens (`2.00×` at 524K)**.
3. **20 Split-projection FITQ 1.0 `SyAv` `t2p5dt3` (`2.5d3.0`) layers (`L0–8, 10–20`):** `2.5 bpw` (`t2p5`, `kS=10`, `keep=512`) on gate (`w1`) and up (`w3`), **`3.0 bpw` (`t3`, `kS=12`, `keep=128`) on down (`w2`)** (`2.67 bpw` effective, `key 357`, `Codebook=5`).
   - **Why split-projection works so well:** in SwiGLU MoE experts, the down projection (`w2`, shape `2304 × 5120`) directly writes into the residual stream and dominates whole-expert output error. Giving `w2` the extra half-bit cuts down-projection error by ~25% for only `+0.17 bpw`.
   - **Why FITQ 1.0 `SyAv` + two-sided Fisher `H_out` beats A4NX at strictly equal bytes:** prior equal-byte codec swaps on DeepSeek-V4.1 left KL unchanged (`+0.0000`) because unweighted L2 minimization spends trellis bits equally across low- and high-importance output channels. Combining FITQ 1.0's `L=32` tail-biting `SyAv` codebook with two-sided block-diagonal Fisher `H_out` and routed-blend `H_in` shifted error off high-Fisher logit directions: every single `2.5d3.0` wave added a linear `−0.000123` to `−0.000125` KL/layer right down to Layer 0, dropping full-model KL from **`0.0378 → 0.0325` (`−13.9%`)** and excess NLL from **`0.0368 → 0.0301` (`−18.2%`)** at **+0.000 MiB** VRAM!
   - **Zero-VRAM `svh` sign-bit packing & unified kernel (`patches/a4nx/patch_moe_prefill_fitq.py`):** `Codebook=5` runs alongside `Codebook=4` (A4NX keys `133/134/229`) inside `_a4nx_ds41_C.so` (dispatched per-layer via int32 marker `0x46495451 = 1179210833` vs `0x83DCD12D = -2082680531`). Linear INT8 operand packing (`store8_i8_fitq`) feeds `m16n8k32` directly without byte swizzling; `svh[col] = copysign(fp16(s_row[col]), out_signs[col])` packs both the pre-H128 scale magnitude `|svh|` and the post-H128 sign flip `sign(svh)` into the existing FP16 `svh` tensor (0 extra tensors, 0 extra VRAM). All **88/88** served FITQ `cb=5` `sm_80` kernels compile with **0 spill bytes** (`<= 128` regs). Decode step latency is identical (`15.88 ms/step`); compute-bound 50K cold prefill trades `−5.4%` (`2,000 → 1,892 tok/s`) for the extra `SyAv` dequant ALU (`(r1 & 0x87878787)*0x11 + r1`).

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
