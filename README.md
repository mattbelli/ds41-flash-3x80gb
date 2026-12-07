# DeepSeek-V4.1-Flash-1017 on 3× 80 GB CMP 170HX (TP3, FITQ 1.0 SyAv + 7× MXFP4)

Serve [DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) on **three 80 GB unlocked/flashed NVIDIA CMP 170HX cards** in **Tensor Parallel 3 (TP3)** with an OpenAI-compatible API: **524,288-token context**, tool calls, reasoning, multimodal image input, DSpark speculative decoding (`N=5`), NVMe-streamed Engram tables, and **bit-exact run-to-run repeatability**.

**v2 (`r1-fitq33`)** upgrades all 33 quantized routed-expert layers from A4NX to **two-sided FITQ 1.0 `SyAv`** (`Codebook=5`) at **strictly equal bytes (`+0.000 MiB` VRAM, zero KV headroom lost)**, cutting API KL divergence by **`-13.9%`** (`0.0378 → 0.0325`, statistically significant across every domain) and reducing the excess NLL gap to original MXFP4 by **`-18.2%`** (`0.0368 → 0.0301`). The Docker image remains 100% backwards-compatible with legacy v1 A4NX shards (`Codebook=4`).

Every routed-expert layer runs on Tensor Cores (**0 `mul1` layers**):
- **7 native MXFP4 layers** (`L9, 24, 25, 26, 28, 29, 35`) — exact original 4.25 bpw weights on the 7 highest-sensitivity layers, served by a custom `sm_80` weight-streaming fast-decode kernel (`M ≤ 32`) and a deterministic data-parallel Marlin kernel (`M > 32`).
- **6 uniform FITQ 1.0 `SyAv` `t3` (`3.0 bpw`) layers** (`L22, 27, 36, 37, 38, 39`) — INT8 Tensor Core `L=32` tail-biting trellis weights (`key 262`, `cb=5`).
- **27 split-projection FITQ 1.0 `SyAv` `t2p5dt3` (`2.5d3.0`) layers** (`L0–8, 10–21, 23, 30–34`) — **2.5 bpw (`t2p5`) on gate/up (`w1`/`w3`), 3.0 bpw (`t3`) on down (`w2`)** (`2.67 bpw` effective, `key 357`, `cb=5`).
- **Dense weights & LM head:** kept at **original native FP8** (not re-quantized).
- **DSpark MTP drafter:** kept at **original native MXFP4**.
- **Vision tower:** BF16 offloaded to pinned host RAM (`0.904 GiB`/card freed) and uploaded on demand for image calls.

## Headline Results (`r1-fitq33` vs v1 `r1-all-tc`)

Measured on **3× 80 GB CMP 170HX** flashed/unlocked (`sm_80`; `126 / 122 / 110 SMs`, `300 W` power limit, `1605 MHz` max core / `1512 MHz` mem; 2× PCIe Gen3 x16 + 1× Gen3 x4, P2P enabled) on an AMD EPYC 7V12 host *(note: stock 74-SM / 170–180 W CMP 170HX cards will score lower in proportion to SM count and clocks)*:

| Metric | v2 `r1-fitq33` (FITQ 1.0 SyAv) | v1 `r1-all-tc` (A4NX) | Notes |
|---|---:|---:|---|
| **KL vs official API** (40 texts, 13,753 pos) | **`0.0325`** | `0.0378` | **`-13.9%`** (`Δ=-0.00526`, 95% CI `[-0.00907, -0.00200]`) |
| **Top-1 agreement / NLL** (`orig 0.1780`) | **`96.6%` / `0.2081`** | `96.3%` / `0.2148` | **`-18.2%`** excess NLL (`code 99.1%`, `prose 93.3%`, `tech 96.8%`) |
| **Domain KL** (`code / prose / tech`) | **`0.0062 / 0.0816 / 0.0154`** | `0.0075 / 0.0936 / 0.0187` | Individually significant in all 3 domains (`-17.5% / -12.8% / -17.8%`) |
| **Run-to-run repeatability** (A vs B) | **`+0.000000`** | `+0.000000` | Bit-exact (`DSV41_MXFP4_DET=1`) |
| **HumanEval** (164 problems, greedy) | **`96.34%`** (`158/164`) | `96.34%` (`158/164`) | `387.4 tok/s` aggregate (`210 s`, `81,352` tokens) |
| **Decode 1 user** (MIA: struct / code / prose) | **`375.0 / 278.2 / 185.3 tok/s`** | `375.3 / 283.6 / 188.6 tok/s` | `15.88–16.21 ms/step` (Labbench: `373.7 / 341.7 / 180.0`) |
| **Decode 4 users** (MIA agg: struct / code / prose) | **`646.6 / 347.3 / 361.5 tok/s`** | `644.6 / 387.4 / 380.1 tok/s` | Per-user median: **`183.8 / 140.6 / 99.5 tok/s`** |
| **Prefill 50K cold** (median of 3) | **`1,892 tok/s`** | `2,000 tok/s` | `-5.4%` (`+1.4 s` on 50K cold due to `SyAv` dequant ALU) |
| **Mixed 1 decode + 50K prefill** (`mixtest`) | **`114.6 tok/s`** + **`666 tok/s`** read | `110.7 tok/s` + `658 tok/s` read | `9000/9000` tokens, `0` errors, `0` Xids |
| **KV cache capacity** | **`1,344,302 tokens`** | `1,344,302 tokens` | **`+0.000 MiB`** delta (`71.53 GiB` weights + `2.56 GiB` KV/card, `2.56×` at `524K`) |
| **Multimodal image check** (`256×256` PNG) | **Pass (`0.37 s`)** | Pass (`0.42 s`) | Host-offloaded BF16 vision tower + aligner |

See [docs/benchmarks.md](docs/benchmarks.md) for the full 4-stage progression (`r1-all-tc → r1-fitq6 → r1-fitq14 → r1-fitq33`) and comparisons against `mul1` and `2.2bpw` PP3 baselines.

## Quick Start

```bash
git clone https://github.com/mattbelli/ds41-flash-3x80gb
cd ds41-flash-3x80gb
cp .env.example .env
# Edit .env and set MODELS_DIR to a fast NVMe path with ~410 GiB free
# (Default WEIGHT_FORMAT=fitq pulls v2 FITQ 1.0 SyAv shards; set WEIGHT_FORMAT=a4nx for legacy v1)
# (Optional: set HF_TOKEN in .env for higher Hugging Face download rate limits)

./tools/download.sh     # ~396 GiB total: 33 FITQ shards + official FP8/7xMXFP4 + official Engram
./start.sh              # builds image on first run (~25-35 min), boots TP3 engine, waits for /health
./start.sh smoke        # chat + tool call + 64x64 PNG image test
```

The OpenAI-compatible API listens on `http://127.0.0.1:8000/v1` with model name `deepseek-v4.1-flash`:

```bash
curl -s http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "deepseek-v4.1-flash",
  "messages": [{"role": "user", "content": "Write a concise Python binary search."}],
  "max_tokens": 256,
  "chat_template_kwargs": {"enable_thinking": false}
}'
```

Stop cleanly with `./stop.sh` (never `kill -9` a multi-GPU vLLM process).

## Hardware Requirements

- **3× 80 GB CMP 170HX** (`sm_80`, unlocked/flashed to 80 GB).
  - **Will NOT fit on 3× 64 GB or 64/40/64 GB cards** — weights + runtime buffers take `71.53 GiB` per card in TP3. For 64/40/64 GB cards, see [AlexBrandes/cmp170hx-deepseek-v41-flash](https://github.com/AlexBrandes/cmp170hx-deepseek-v41-flash) (`2.2bpw` PP3).
- **PCIe P2P strongly recommended** for TP3 (run `./tools/p2p_check.sh` to verify links and P2P). Our test box runs 2× Gen3 x16 + 1× Gen3 x4 with P2P enabled (`P2P=1`). If P2P is unavailable, set `P2P=0` in `.env` (slower all-reduces).
- **Linux x86-64**, NVIDIA driver supporting CUDA 13 + P2P, Docker + NVIDIA Container Toolkit, `curl`, `python3`, `bc`.
- **~410 GiB free on fast NVMe SSD**:
  - `142.9 GiB`: 33 custom FITQ 1.0 `SyAv` shards from [Mbelli1/DeepSeek-V4.1-Flash-1017-FITQ-3.0bpw-3x80GB](https://huggingface.co/Mbelli1/DeepSeek-V4.1-Flash-1017-FITQ-3.0bpw-3x80GB) *(or legacy A4NX from [Mbelli1/DeepSeek-V4.1-Flash-1017-A4NX-3.0bpw-3x80GB](https://huggingface.co/Mbelli1/DeepSeek-V4.1-Flash-1017-A4NX-3.0bpw-3x80GB))*
  - `64.6 GiB`: official non-expert FP8/MTP/vision + 7 native MXFP4 layers (`9, 24, 25, 26, 28, 29, 35`) + tokenizer
  - `189 GiB`: official Engram tables (shards 47–48, streamed from NVMe during inference)
  - No LibertAI `mul1` download is needed (0 `mul1` layers).
- **64 GB+ host RAM** (128 GB recommended — spare RAM caches Engram rows and holds the `0.904 GiB` pinned vision offload buffer).

## Weight Allocation (`r1-fitq33`, ~2.99 bpw avg routed experts)

| Layers | Count | Format | Effective bpw | Role |
|---|---:|---|---:|---|
| `9, 24, 25, 26, 28, 29, 35` | 7 | **Native MXFP4** (original) | `4.25` | Highest-sensitivity routed layers (zero re-quantization loss) |
| `22, 27, 36, 37, 38, 39` | 6 | **FITQ 1.0 `SyAv` `t3`** (`keep=128`) | `3.00` | Secondary sensitive & late layers (`-5.1%` KL alone vs A4NX) |
| `0–8, 10–21, 23, 30–34` | 27 | **FITQ 1.0 `SyAv` `t2p5dt3`** (`w1/w3 @ 2.5`, `w2 @ 3.0`) | `2.67` | Remaining layers (`keep=512` gate/up, `keep=128` down; linear `-0.000123`/layer KL gain) |
| MTP / DSpark drafter (`40–42`) | 3 | **Native MXFP4** (original) | `4.25` | Full drafter fidelity for high speculative acceptance |
| Dense (attn, MLA, indexer, shared, head) | all | **Native FP8** (original, 32×32 UE8M0) | `8.0+` | Untouched official dense weights |
| Vision tower & aligner | — | **BF16** (host-offloaded) | `16.0` | `0 B` VRAM at rest; uploaded per image request |

Total checkpoint size on disk (excluding 189 GiB Engram): **`207.45 GiB` (`222.75 GB`)** — byte-identical to v1.

## Encoding Methods & Our Optimizations on Top of `Morrowmake/fitq`

All 33 FITQ routed-expert shards were encoded directly from DeepSeek's original `MXFP4` (`E2M1 + E8M0`) weights (never re-quantized from `mul1` or A4NX) using **Morrowmake's official FITQ 1.0 converter** ([`Morrowmake/fitq`](https://github.com/Morrowmake/fitq) `ab9047b`) as our mathematical foundation, plus **substantial engineering and CUDA kernel optimizations we built on top** (all included in [`encode/fitq/`](encode/fitq/), [`encode/fitq/fitq_upstream_speedups.patch`](encode/fitq/fitq_upstream_speedups.patch), and [`encode/README.md`](encode/README.md)):

### Encoding Pipeline (Built on `Morrowmake/fitq` 1.0 `SyAv`)
1. **Two-sided Fisher `H_out` (all 40 layers, `1h 03m` across 3× CMP 170HX):** Computed over `128` rows of a broad 6-domain calibration corpus (`calib-v2`: code, prose/books, wiki/tech, math/reasoning, multilingual, web — zero 12-word overlap with our 40-text KL suite) via `fitq.convert.hout` (`--experts grouped_seq`, clamped SwiGLU `limit=10.0`, `--sums split`, `--row-chunk off`, deterministic cuBLAS), then extracted into compact `1.78 GiB/layer` `experts-L<LL>.pt` files (bitrate-independent and reusable for future `3.0` / `3.5` / `4.0` encodes).
2. **Routed-blend `H_in` (524,288 tokens/layer, `~19 min` for 27 layers on 3× CMP 170HX):** Captured `256` rows (`33` call chunks, `~5.1 GiB`/layer) of exact hidden states and top-6 routing `(x, topk_ids, topk_weights)` through the original MXFP4 trunk, combined per expert via `expert_hessians(..., mode="blend", eps=0.01, N=2*D)`.
3. **Full `1x` two-sided block LDLQ + `SyAv` trellis search (no quality shortcuts):** Randomized Hadamard Transform (`max_block_in=128, max_block_out=128`) with pinned shared `gate_up` input signs (`suh`). All 6 uniform `3.0` layers encoded at `t3` (`kS=12`, `keep=128`); all 27 split `2.5d3.0` layers encoded at full official `1x` effort (`t2p5` `kS=10`, `keep=512` on gate/up; `t3` `keep=128` on down — confirmed via `L34` beam sweep to beat `keep=256` by `-2.22%` and `keep=128` by `-5.72%` on two-sided Fisher error).
4. **Zero-VRAM output sign + scale packing:** `svh[col] = copysign(fp16(s_row[col]), out_signs[col])` encodes both the pre-H128 rotated scale `|svh|` and the post-H128 output sign flip `sign(svh)` inside the existing FP16 `svh` tensor (`+0.000 MiB` VRAM delta vs A4NX, marker `0x46495451 = 1179210833`).
5. **Verification gates:** Normative round-trip decode checked on every block (`rt_max <= 2.9e-7`), all `33 × 384 = 12,672` experts passed held-out verification (`0` bad experts), all `88/88` served `sm_80` FITQ `cb=5` kernels compiled with `0` spill bytes, and standalone 1-card GPU rank-checks passed `10/10` on both `key=262` (`t3`) and `key=357` (`t2p5dt3`).

### What We Added on Top of `Morrowmake/fitq` (Strictly Lossless / Bit-Exact Speedups)

Out of the box, encoding DeepSeek-V4.1-Flash's 384 experts/layer on 128 GB host RAM + CMP 170HX (`sm_80`) and Tesla V100 (`sm_70`) hit severe CPU RAM bottlenecks and GPU register spilling. We built and verified four lossless layers on top of `Morrowmake/fitq`:

| Hardware (`2.5d3.0`, 16-exp block, full `keep=512/128`) | Stock `Morrowmake/fitq` | With Our Optimizations | Speedup | Verified Parity (`proxy2_gu` / `ho_exp` / `rt_max`) |
|---|---:|---:|---:|---|
| **CMP 170HX (`sm_80`, `--expert-chunk 16`)** | `264.6 s` (`~1h 45m`/L) | **`183.5 s`** (`1h 04m–1h 13m`/L) | **`1.44×`** | `0.015347` vs `0.015348` / `0.30048` vs `0.30050` / `1.17e-7` |
| **Tesla V100-SXM2 (`sm_70`, `--expert-chunk 16`)** | `530.0 s` (`~3h 32m`/L) | **`283.6 s`** (`~1h 53m`/L) | **`1.87×`** | `0.015345` vs `0.015348` / `0.30066` vs `0.30050` / `1.17e-7` |
| **5-GPU fleet (`3× CMP + 2× V100`, 19 layers)** | `~8h 30m` | **`5h 52m`** (`~3.7 layers/hr`) | **`1.45×`** | `0` bad experts, `0` thermal trips |

- **13× host-RAM cut in `deepseek_v41.py` (`108.8 → 8.32 GiB`/rank):** Upstream decoded all 384 MXFP4 experts per layer into two `54.4 GiB` FP32 CPU arrays (`326 GiB` across 3 shards). Keeping MXFP4 packed (`6.7 GiB`) and GPU-LUT dequantizing straight into BF16 dropped peak host RSS to `8.32 GiB`/rank (`8.08 s/layer`, bit-exact `torch.equal == True`).
- **Bit-exact `pmfast32.cu` register-spill elimination (`1.92×` V100 `t2p5`, `1.59×` V100 `t3`, `1.23×` CMP `t2p5`, `1.16×` CMP `t3`):** `ptxas -v` / SASS inspection uncovered heavy local-memory spilling inside `syav_fwd_2b` (`160 B` stores / `596 B` loads on V100 `sm_70`; `100 B / 292 B` on CMP `sm_80`). We eliminated the spill, added `KS=10` 8-slot and `KS=12` 1-slot uniform SMEM broadcast + direct multi-entry passes, removed the inner-loop `volatile` compiler barrier, and added adaptive `BUF=1024/2048` + 4-block/SM `NT=256` launch (`BIT_EXACT=True` against generic `pm_viterbi` on both `sm_70` and `sm_80`).
- **Exact linear-algebra & rotation speedups (`rounding.py`, `twosided.py`, `encode_fitq_layer.py`):** Replaced `cholesky_inverse` with the exact identity `solve_triangular(cholesky(H.flip(0,1)), I).flip(0,1)` (`4.25e-14` relative error, `~2×` faster), added batched 3D `_diag_block_inv_3d` (`5.2×` faster `Hop` init), vectorized `_blk_bmm_wavefront` (`0.0` diff), FP64 Fast Walsh-Hadamard Transform rotations (`max_diff=0.0`), GPU MXFP4 decode, GPU stream packing/round-trip decode, cached `H_in` routing + async chunk prefetch, hybrid CPU+GPU Cholesky with overlapped background `down` Cholesky, and zero-copy `cublasGemmEx(FP16→FP32)` Tensor Core Gram on V100 (`6.37×` faster than FP32 with an automatic `|x|>32768` FP32 guard).
- **Resumable 5-GPU heterogeneous fleet + thermal guard (`encode/fitq/`):** Lock-coordinated `3× CMP + 2× V100` workers running `--expert-chunk 16` (`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, V100 container RSS `3.3–7.3 GiB` / VRAM `16.5 GiB`) under an always-on multi-host core + HBM thermal guard (`gpu_thermal_guard.py`, `0` trips).

## Reasoning & Thinking Control

Thinking is enabled by default in DeepSeek-V4.1-Flash's chat template:
- Turn off thinking: `"chat_template_kwargs": {"enable_thinking": false}`
- Control effort: top-level `"reasoning_effort"` (`none`, `low`, `high`, `xhigh`, `max`).

## Repository Layout

| Path | Description |
|---|---|
| [`docker/Dockerfile`](docker/Dockerfile), [`docker/build.sh`](docker/build.sh) | Reproducible source build from pinned upstream commits + TP3/MXFP4/A4NX + FITQ 1.0 `SyAv` (`cb=5`) extensions |
| [`patches/`](patches/) | Anchored patch scripts & CUDA kernel sources (`tp3`, `mxfix`, `fair`, `opt1`, `opt3`, `a4nx` + `patch_moe_prefill_fitq.py` / `patch_exl3_fitq.py`) |
| [`tools/`](tools/) | `download.sh`, `fetch_official_tensors.py`, `make_hybrid.py` (FITQ default + A4NX compat), `quantization_config.json`, `smoke.py`, `p2p_check.sh` |
| [`encode/`](encode/) | Full FITQ 1.0 `SyAv` two-sided pipeline + bit-exact `fitq_upstream_speedups.patch` ([`encode/fitq/`](encode/fitq/)) and legacy A4NX scripts ([`encode/README.md`](encode/README.md)) |
| [`docs/architecture.md`](docs/architecture.md) | Deep dive into TP3 padding, FITQ `cb=5` (`keys 261/262/357`) & `svh` packing, MXFP4 determinism/fast-decode, and fair scheduling |
| [`docs/benchmarks.md`](docs/benchmarks.md) | Full 4-stage KL progression (`r1-all-tc → fitq6 → fitq14 → fitq33`), speed, concurrency, and stability tables |
| [`NOTICE.md`](NOTICE.md) | Complete upstream credits, pinned SHAs, and licences (MIT / Apache-2.0 / AGPL-3.0-only) |

## Acknowledgements

This recipe stands on the shoulders of the CMP 170HX and vLLM open-source community — especially **Morrowmake** (`fitq` 1.0 `SyAv` codebook & two-sided Fisher converter, plus `vllm-cmp170hx` / `dsv4_moe` MXFP4 decode and copy-engine all-reduce), **Alex Brandes** (A4NX codebook, encoder, and `sm_80` INT8 Tensor Core MoE kernel framework), **GNmac-lab** (the 4-card CMP 170HX vLLM patch stack), **Curtis White** (hybrid FP8+EXL3 checkpoint layout), **zebgop-ops**, **kaka86mm**, **HalfVulpes**, **vcruz305** (`vllm-exl3`), **turboderp** (`exllamav3`), **FlashInfer**, and **DeepSeek**. See [NOTICE.md](NOTICE.md) for every exact commit and licence.
