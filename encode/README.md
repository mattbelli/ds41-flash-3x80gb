# Encoding the Routed-Expert Shards (FITQ 1.0 SyAv All-40 `3.0 bpw`, `2.5d3.0`, & Legacy A4NX)

You do **not** need to run these scripts to serve the model — `./tools/download.sh` pulls the pre-encoded shards directly from Hugging Face. This directory documents and reproduces:
- **All 40/40 uniform `3.0 bpw` (`t3`) FITQ 1.0 `SyAv` shards** (`Mbelli1/DeepSeek-V4.1-Flash-1017-FITQ-3.0bpw`, `190.50 GiB`, `15,360` experts)
- **v2/v3 `2.5d3.0` + `t3` FITQ 1.0 `SyAv` shards** (`Mbelli1/DeepSeek-V4.1-Flash-1017-FITQ-3.0bpw-3x80GB`, `142.92 GiB`; combined with `t3` for v3 `hyb6mx-14t3` at KL `0.0307`)
- **Legacy v1 A4NX shards** (`Mbelli1/DeepSeek-V4.1-Flash-1017-A4NX-3.0bpw-3x80GB`, KL `0.0378`)

---

## v2 / v3 Pipeline: Two-Sided FITQ 1.0 `SyAv` (`encode/fitq/`)

Every routed-expert layer (`40/40` uniform `t3` at `3.0 bpw` + `27` split `t2p5dt3` at `2.5/2.5/3.0 bpw`) is encoded directly from DeepSeek's original `MXFP4` (`E2M1 + E8M0`) weights using **Morrowmake's FITQ 1.0 `SyAv`** (`V=4`, `L=32` tail-biting trellis, centre `32347/256`) with **two-sided block-diagonal Fisher `H_out`** and **routed-blend `H_in`**.

### 1. Calibration Corpus (`calib-v2`)
- **6-domain diverse corpus** covering code, prose/books, technical/wiki, math/reasoning, multilingual, and general web text, filtered for zero 12-word overlap with our 40-text API KL evaluation suite.
- Both `H_in` and `H_out` are measured from the **original untouched MXFP4/FP8 model** and are **100% bitrate-independent** — once captured on disk, the same `H_in` and `H_out` files can encode any target bitrate (`t2`, `t2p5`, `t3`, `t3p5`, `t4`, etc.) with zero recapture.

### 2. Stage 1 — Full 40-Layer Two-Sided Fisher `H_out` (`run_hout_3cmp.sh`)
- Built with official `Morrowmake/fitq` (`ab9047b`) `fitq.convert.hout`, sharded across 3× CMP 170HX (`--block 0/3, 1/3, 2/3`), `128` rows of `calib-v2`, `--experts grouped_seq` (clamped SwiGLU `limit=10.0`), `--sums split` (BF16 Tensor Core Gram with FP32 hi/lo split), `--row-chunk off`, and `CUBLAS_WORKSPACE_CONFIG=:4096:8`.
- **Upstream RAM fix (`deepseek_v41.py` in `fitq_upstream_speedups.patch`):** Upstream decoded all 384 MXFP4 experts per layer into two `54.4 GiB` FP32 CPU arrays (`108.8 GiB`/rank). Keeping MXFP4 packed (`6.7 GiB`) and GPU-LUT dequantizing directly into BF16 cut peak host RSS to `8.32 GiB`/rank and load time to `8.08 s/layer` (bit-exact `torch.equal == True`).
- Wall time across 3× CMP 170HX: **`1h 03m`** for all 40 layers, CPU-merged and SHA-256 verified, then extracted into compact `1.78 GiB/layer` `experts-L<LL>.pt` files (all 40 layers reusable).

### 3. Stage 2 — Routed-Blend `H_in` Capture (`capture_hin_pilot.py`)
- Captures `256` rows (`524,288` tokens, `33` call chunks, `~5.1 GiB`/layer) of exact hidden states and top-6 routing `(x, topk_ids, topk_weights)` through the original MXFP4 trunk (`~19 min` for 27 layers across 3× CMP 170HX).
- Consumed per-expert via `fitq.convert.capture.expert_hessians(..., mode="blend", eps=0.01, N=2*D)` so both routed tokens and global layer covariance regularize rarely-routed experts.

### 4. Stage 3 — Two-Sided Block LDLQ + `SyAv` Trellis Encode (`encode_fitq_layer.py`)
- **Rotations:** Randomized Hadamard Transform (`Rotations(seed=0, max_block_in=128, max_block_out=128)`) with shared pinned input signs (`suh`) across `gate` and `up` so one input transform serves both projections.
- **Trellis effort (official `1x`, no quality shortcuts):**
  - `6` uniform `3.0` layers (`L22, 27, 36, 37, 38, 39`): `t3` (`kS=12`, `keep=128`) on `w1`, `w3`, `w2`.
  - `27` split `2.5d3.0` layers (`L0–8, 10–21, 23, 30–34`): `t2p5` (`kS=10`, `keep=512`) on `w1`/`w3` and `t3` (`kS=12`, `keep=128`) on `w2`.
  - *(An `L34` beam sweep confirmed `keep=512` beats `keep=256` by `-2.22%` and `keep=128` by `-5.72%` on Fisher two-sided proxy error `proxy2_gu`, so all 27 split layers were encoded at full `keep=512`.)*
- **Zero-VRAM output sign + scale packing:** FITQ's output rotation requires both a rotated-basis row scale `s_row >= 0` (applied before inverse `H128`) and an output sign vector `out_signs ∈ {±1}` (applied after inverse `H128`). We pack both into the existing FP16 `svh` tensor as `svh[col] = copysign(fp16(s_row[col]), out_signs[col])` — **`+0.000 MiB` VRAM delta** vs A4NX (`1,344,302` KV tokens preserved identically) — and tag each projection with int32 marker `1179210833` (`0x46495451`, `"FITQ"`).

### 5. Strictly Lossless Encoder Speedups (`fitq_upstream_speedups.patch`)
Profiling `pmfast32.cu` via `ptxas -v` and SASS exposed heavy local-memory register spilling inside `syav_fwd_2b` (`160 B` stores / `596 B` loads on V100 `sm_70`; `100 B` / `292 B` on CMP `sm_80`) alongside avoidable Cholesky and `H_in` Gram overhead. Applying [`fitq/fitq_upstream_speedups.patch`](fitq/fitq_upstream_speedups.patch) against `Morrowmake/fitq` (`ab9047b`) plus our `encode_fitq_layer.py` optimizations delivered **bit-exact** speedups (`BIT_EXACT=True` vs generic `pm_viterbi` on both `sm_70` and `sm_80`):

| Hardware (`2.5d3.0`, 16-exp block, full `keep=512/128`) | Baseline | Optimized | Speedup | Parity (`proxy2_gu` / `ho_exp` / `rt_max`) |
|---|---:|---:|---:|---|
| **CMP 170HX (`sm_80`, `--expert-chunk 16`)** | `264.6 s` (`~1h 45m`/L) | **`183.5 s`** (`1h 04m–1h 13m`/L) | **`1.44×`** | `0.015347` vs `0.015348` / `0.30048` vs `0.30050` / `1.17e-7` |
| **Tesla V100-SXM2 (`sm_70`, `--expert-chunk 16`)** | `530.0 s` (`~3h 32m`/L) | **`283.6 s`** (`~1h 53m`/L) | **`1.87×`** | `0.015345` vs `0.015348` / `0.30066` vs `0.30050` / `1.17e-7` |

Key lossless changes:
1. **`pmfast32.cu` (`sm_70` & `sm_80` bit-exact):** eliminated register spilling in `syav_fwd_2b`, added `KS=10` 8-slot and `KS=12` 1-slot uniform SMEM broadcast + direct multi-entry passes, removed inner-loop `volatile` barrier, and added adaptive `BUF=1024/2048` & 4-block/SM `NT=256` launch (`1.92×` on V100 `t2p5`, `1.59×` on V100 `t3`, `1.23×` on CMP `t2p5`, `1.16×` on CMP `t3`).
2. **`rounding.py` & `twosided.py`:** exact `solve_triangular(cholesky(H.flip(0,1)), I).flip(0,1)` for `hinv_chol` (`4.25e-14` relative error, nearly `2×` faster), batched 3D `_diag_block_inv_3d` (`5.2×` faster `Hop` init), and vectorized `_blk_bmm_wavefront` (`0.0` diff).
3. **`encode_fitq_layer.py`:** GPU MXFP4 decode, cached `H_in` routing + 1-chunk disk prefetch, V100 FP16 Tensor Core `F.linear` + zero-copy `cublasGemmEx(FP16→FP32)` Gram (`6.37×` faster with automatic `|x|>32768` FP32 guard), FP64 FWHT rotations, hybrid CPU+GPU Cholesky + overlapped background `down` Cholesky, GPU stream packing/round-trip decode, and `--expert-chunk 16` with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (V100 reserved VRAM `16.5 GiB`, container RSS `3.3–7.3 GiB` safely inside 12 GiB per card).

With all 5 GPUs (`3× CMP 170HX + 2× V100-SXM2-32GB`, watched by `gpu_thermal_guard.py`, `0` thermal trips), the remaining 19 `2.5d3.0` layers encoded, verified, and assembled in **`5h 52m`** (`~3.7 layers/hr`).

- **Lossless `--gate-up-only` + `--reuse-down` (`t2p5dt3 → t3` upgrade):** Because `t2p5dt3` already encodes `down_proj` (`w2`) at full `1x` `t3` using the identical `H_in`/`H_out` inputs, upgrading all 27 `t2p5dt3` layers to full `3.0 bpw` (`t3`) skipped the redundant `down_proj` pass (`--gate-up-only` in `encode_fitq_layer.py`) and merged the bit-exact `w2` tensors from each verified `L<LL>-fitq-t2p5dt3.safetensors` shard (`--reuse-down` in `assemble_fitq_layer.py`, verified by `--reuse-down-blocks` in `check_fitq_layer.py`), producing byte-for-byte identical shards (`5,113,672,904` / `5,113,677,520` B) ~1.5× faster. The 7 native MXFP4 layers (`9, 24, 25, 26, 28, 29, 35`) had their full `H_in` captured and were encoded end-to-end across all 3 projections to complete all **`40/40` `t3` shards (`15,360` experts, `0` bad, max `rt_decode_max_rel = 2.904e-7`)**.

### 6. Verification Gate (`check_fitq_layer.py`, `assemble_fitq_layer.py`, `fitq_rank_check.py`)
- Every block's first expert is round-trip decoded immediately during encoding (`rt_max <= 2.904e-7` across all 40 `t3` and 27 `t2p5dt3` shards).
- All `40 × 384 = 15,360` `t3` experts and all `27 × 384 = 10,368` `t2p5dt3` experts passed verification (`0` bad experts, `0` non-finite values; per-layer stats recorded in each HF repo's `manifest.json`).
- Standalone 1-card GPU rank-check (`fitq_rank_check.py`, comparing the compiled `sm_80` CUDA kernel against exact FP32 reconstruction across 10 decode/prefill shapes) passed `10/10` on both `key=262` (`t3`) and `key=357` (`t2p5dt3`).

### FITQ Files (`encode/fitq/`)

| File | Purpose |
|---|---|
| `fitq_upstream_speedups.patch` | Bit-exact speedup + low-RAM patch against `Morrowmake/fitq` (`ab9047b`) |
| `run_hout_3cmp.sh` | 3-card sharded two-sided Fisher `H_out` builder + `experts-L<LL>.pt` extractor |
| `capture_hin_pilot.py` | Routed-blend `H_in` activation & routing capture (`524K` tokens/layer, all 40 layers) |
| `fetch_mxfp4_layer_hf.py` | Single-layer HTTP range fetcher for native MXFP4 (`w1/w3` or full `w1/w3/w2`) directly from HF |
| `encode_fitq_layer.py` | Resumable 16-expert-block two-sided FITQ 1.0 `SyAv` encoder (`--gate-up-only` + `--self-test-cpu` included) |
| `check_fitq_layer.py` | Per-layer 384-expert verification gate (`CHECK.json`, supports `--reuse-down-blocks`) |
| `assemble_fitq_layer.py` | Assembles 24 verified blocks into `L<LL>-fitq-<tag>.safetensors` (supports bit-exact `--reuse-down`) |
| `fitq_rank_check.py` | 1-card exact GPU kernel numerical check for `key=262` (`t3`) and `key=357` (`t2p5dt3`) |
| `worker_cmp_fitq.sh`, `worker_v100_fitq.sh`, `launch_5card_encode.sh` | Lock-coordinated 5-GPU fleet workers with automatic `--gate-up-only` / `--reuse-down` detection |
| `gpu_thermal_guard.py` | Multi-host active core + HBM thermal guard daemon (`soft 80 °C` / `resume 72 °C` / `hard 85 °C`) |
| `make_fitq_overlay.py`, `make_fitq_custom.py` | Zero-copy symlink overlay builders for testing arbitrary MXFP4 / `t3` / `t2p5dt3` 40-layer mixes |

---

## Legacy v1 Pipeline: Deterministic A4NX (`encode/`)

1. **Source weights:** Dequantized directly from DeepSeek's original `MXFP4` routed experts.
2. **Real Hessian capture:** `250 × 2,048` rows (`512,000` tokens) using `exllamav3`'s diverse default mix (`c4`, `code`, `multilingual`, `technical`, `wiki`, `tiny`, `random`), zero 12-word overlap with our 40-text KL suite. Gate/up share each layer's 512K-token Hessian; down uses per-expert `a^T a` over 64,000 rows through each expert's original MXFP4 gate/up (`swiglu_limit=10.0`).
3. **Deterministic A4NX Viterbi encoder (`a4nx_encode_real.py` + `q4n_det.py`):** `AlexBrandes/exllamav3` (`a4nx` branch) with `EXL3_Q4N_BEAM=128`, `EXL3_Q4N_SCALE_BEAM=16`, `apply_out_scales=True`, `L = 32 − KV`, patched with an order-independent warp ballot scan (`Q4N_DETERMINISTIC=1`).
4. **Verification gate (`check_layer.py` + `assemble_layer.py`):** Independently checked all `12,672` experts on `12,288` held-out rows (`0` bad experts).
