# DeepSeek-V4.1-Flash-1017 on 3× 80 GB CMP 170HX (TP3, FITQ 1.0 SyAv + MXFP4)

Serve [DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) on **three 80 GB unlocked/flashed NVIDIA CMP 170HX cards** in **Tensor Parallel 3 (TP3)** with an OpenAI-compatible API: **524,288-token context**, tool calls, reasoning, multimodal image input, DSpark speculative decoding (`N=5`), NVMe-streamed Engram tables, and **bit-exact run-to-run repeatability**.

**v3 (`hyb6mx-14t3`, new default)** uses our newly encoded **all-40 `3.0 bpw` FITQ 1.0 `SyAv` shard library** ([Mbelli1/DeepSeek-V4.1-Flash-1017-FITQ-3.0bpw](https://huggingface.co/Mbelli1/DeepSeek-V4.1-Flash-1017-FITQ-3.0bpw)) to swap `L35` out of MXFP4 and upgrade the 8 highest-impact `2.5d3.0` layers (`L21, L23, L30–35`) to uniform `3.0 bpw` (`t3`) while keeping the early-layer prose anchor `L09` in native MXFP4. Result: **KL drops to `0.0307`** (**`-5.5%`** vs v2 `r1-fitq33`, **`-18.7%`** vs v1 A4NX — statistically significant across **every domain**, including **`-0.0039`** on prose), **HumanEval climbs to `159/164` (`96.95%`)**, and GPU KV lands cleanly at **`1,049,935` tokens (`2.00×` concurrency at 524K)**.

Prefer extra KV headroom (`2.71×` / `1.42M` tokens at 524K) or a single-repo pure `3.0 bpw` pack? Switch presets with one line in `.env` (`WEIGHT_PRESET=hyb6mx-dropL35`, `r1-fitq33`, `all40-t3`, or legacy `r1-all-tc`).

Every routed-expert layer runs on Tensor Cores (**0 `mul1` layers**):
- **6 native MXFP4 layers** (`L9, 24, 25, 26, 28, 29`) — exact original `4.25 bpw` weights on the 6 core sensitivity/prose-anchor layers, served by a custom `sm_80` weight-streaming fast-decode kernel (`M ≤ 32`) and a deterministic data-parallel Marlin kernel (`M > 32`).
- **14 uniform FITQ 1.0 `SyAv` `t3` (`3.0 bpw`) layers** (`L21, 22, 23, 27, 30–39`) — INT8 Tensor Core `L=32` tail-biting trellis weights (`key 262`, `cb=5`).
- **20 split-projection FITQ 1.0 `SyAv` `t2p5dt3` (`2.5d3.0`) layers** (`L0–8, 10–20`) — **2.5 bpw (`t2p5`) on gate/up (`w1`/`w3`), 3.0 bpw (`t3`) on down (`w2`)** (`2.67 bpw` effective, `key 357`, `cb=5`).
- **Dense weights & LM head:** kept at **original native FP8** (not re-quantized).
- **DSpark MTP drafter:** kept at **original native MXFP4**.
- **Vision tower:** BF16 offloaded to pinned host RAM (`0.904 GiB`/card freed) and uploaded on demand for image calls.

## Headline Results (v3 `hyb6mx-14t3` vs v2 `r1-fitq33` vs v1 `r1-all-tc`)

Measured on **3× NVIDIA GA100 flashed/unlocked to A100 80GB PCIe** (`10de:20b5`, `81,920 MiB`, VBIOS `92.00.A0.00.03`; `sm_80`, `126 / 122 / 110 SMs`, `300 W` power limit, `1605 MHz` max core / `1512 MHz` mem; PCIe **P2P enabled**) on an AMD EPYC 7V12 host *(note: stock 74-SM / 170–180 W CMP 170HX cards will score lower in proportion to SM count and clocks)*.

The host now runs the **PCIe Gen4** Tyan `S8030GM2NE` (x16/x16/x4); it previously ran the **Gen3** Supermicro `H11SSL-i`. Quality, capacity and the v3-vs-v2-vs-v1 comparison were measured on the Gen3 board; **decode and prefill speed under the current Gen4 rig** is the second table.

### Quality & capacity (checkpoint properties; measured on the Gen3 board, not re-measured on Gen4)

| Metric | **v3 `hyb6mx-14t3` (Default)** | v2 `r1-fitq33` | v1 `r1-all-tc` (A4NX) | Notes |
|---|---:|---:|---:|---|
| **KL vs official API** (40 texts, 13,753 pos) | **`0.0307`** | `0.0325` | `0.0378` | **`-5.5%`** vs v2 (`-0.00179` sig), **`-18.7%`** vs v1 (`-0.00705` sig) |
| **Top-1 agreement / NLL / Misses** (`orig 0.1780`) | **`96.8%` / `0.2080` / `57`** | `96.6%` / `0.2081` / `67` | `96.3%` / `0.2148` / `69` | `code 99.1%`, **`prose 93.7%`**, **`tech 97.0%`** |
| **Domain KL** (`code / prose / tech`) | **`0.0054 / 0.0777 / 0.0145`** | `0.0062 / 0.0816 / 0.0154` | `0.0075 / 0.0936 / 0.0187` | Individually significant win vs v2 in **all 3 domains** |
| **Run-to-run repeatability** (A vs B) | **`+0.000000`** | `+0.000000` | `+0.000000` | Bit-exact (`DSV41_MXFP4_DET=1`) |
| **HumanEval** (164 problems, greedy) | **`96.95%` (`159/164`)** | `96.34%` (`158/164`) | `96.34%` (`158/164`) | Accuracy; v3 aggregate `396.4 tok/s` (`207 s`, `82,060` tokens) measured on Gen3 |
| **KV cache capacity** | **`1,049,935 tokens`** | `1,344,302 tokens` | `1,344,302 tokens` | `72.11 GiB` weights + `1.99 GiB` KV/card (**`2.00×`** at `524K`) |
| **Multimodal image check** (`256×256` PNG) | **Pass (`0.37 s`)** | Pass (`0.37 s`) | Pass (`0.42 s`) | Host-offloaded BF16 vision tower + aligner |

### Decode & prefill speed on the current rig (Gen4 vs Gen3)

Both columns are the **same checkpoint** (`hyb6mx-14t3`) on the **same image** (`vllm-ampere-next:prod-20261209`), so the delta is purely the **PCIe Gen3 → Gen4 link upgrade** (`8.0 → 16.0 GT/s`): cards, weights, preset and tuning were untouched. `nvidia-smi topo -p2p r` reads `OK` on all three pairs, ECC is enabled with `0` uncorrectable errors, and the boot plus the benchmark run carried **`0` NVRM Xids**.

| Benchmark | Gen3 `H11SSL-i` | **Gen4 `S8030GM2NE` (current rig)** | Gain |
|---|---:|---:|---:|
| **1-user structured** (labbench) | `369.6 tok/s` | **`398.9 tok/s`** (peak `399.5`) | **`+7.9%`** |
| **1-user code** (labbench) | `354.5 tok/s` | **`370.5 tok/s`** | **`+4.5%`** |
| **1-user prose** (labbench) | `192.0 tok/s` | **`194.8 tok/s`** | **`+1.5%`** |
| **1-user step latency** (mia) | `15.80–16.64 ms` | **`14.68–15.23 ms`** | **`7–8.5%` faster/step** |
| **4-user structured** (per-user / agg) | `204.9` / `691.7 tok/s` | **`246.3` / `794.4 tok/s`** | **`+20.2%` /u · `+14.8%` agg** |
| **4-user code** (per-user / agg) | `158.9` / `288.8 tok/s` | **`190.3` / `302.9 tok/s`** | **`+19.8%` /u · `+4.9%` agg** |
| **4-user prose** (per-user / agg) | `97.5` / `354.0 tok/s` | **`124.6` / `431.6 tok/s`** | **`+27.8%` /u · `+21.9%` agg** |
| **4-user step latency** (mia) | `7.02–7.69 ms` | **`6.04–6.32 ms`** | **`12–17.8%` faster/step** |
| **50K cold prefill** (median of 3) | `3,325 tok/s` (`15.05 s`) | **`4,318 tok/s`** (`11.53–11.59 s`; runs `3,459` / `4,340` / `4,318`) | **`+29.9%` (`-3.5 s`)** |

- **Gen3 baseline per row:** labbench and 4-user MIA from the Gen3 `live-cutover` run (`gmu968`); 1-user MIA step latency and 50K prefill from Gen3 Phase 3E Clean (`16.09 / 16.64 / 15.80 ms`; `3,325 tok/s`, runs `2,757 / 3,325 / 3,328`).
- **Why 1-user MIA is quoted as step latency:** raw per-draft-step latency improved on all three (`16.09 → 15.00`, `16.64 → 15.23`, `15.80 → 14.68 ms`), but greedy `temperature=0` trajectories shifted under the new GPU rank order, so acceptance fell (`0.76 → 0.63` code, `0.44 → 0.37` prose) and per-step `tok/s` followed it (`282.4 → 269.1`, `202.0 → 194.2`). On labbench and all `4u` cases both metrics improved.
- **Not re-run on Gen4:** KL/top-1/domain KL, HumanEval accuracy, KV capacity, multimodal check, and the mixed 1-generator + 50K-reader `mixtest` (Gen3: `76.0 tok/s` decode + `508 tok/s` read, `9000/9000` tokens, `0` errors).
- **This repo's own v3 image on the Gen3 board** measured Labbench `374.4 / 332.2 / 189.7`, MIA `374.7 / 280.0 / 183.9`, and 50K prefill `1,799 tok/s` (see `docs/benchmarks.md` for the full v3/v2/v1 Gen3 tables).

### PCIe Gen3 → Gen4 (`Tyan S8030GM2NE`, 2026-12-12)

The host board was swapped from the Supermicro `H11SSL-i` (PCIe **Gen3**) to a Tyan `S8030GM2NE` (PCIe **Gen4**). Numerically the per-user `4u` gains are the clearest signal because they isolate the all-reduce wait: structured `204.9 → 246.3`, code `158.9 → 190.3`, prose `97.5 → 124.6 tok/s` (`+20.2% / +19.8% / +27.8%`), with step latency down `-12.1%` … `-17.8%` (`7.26 → 6.04`, `7.02 → 6.17`, `7.69 → 6.32 ms`).

- **Link width is now the only remaining lever:** one card (`0000:01:00.0`, serial `1322921014934`) still negotiates **Gen4 x4** because it lacks the 12× `0201` lane capacitors on lanes 4–15. It carries `~54.6 GB` of all-reduce traffic per 50K prefill, so fitting those capacitors is projected at **`~5,400–5,900 tok/s`** 50K prefill (`+25–35%`), `410+ tok/s` 1u and `830+ tok/s` 4u aggregate.
- **Full analysis & raw receipts:** [`vllm-ampere-next/S8030_GEN4_RESULTS.md`](https://github.com/mattbelli/cmp-llm-lab/blob/main/vllm-ampere-next/S8030_GEN4_RESULTS.md) and [`results/s8030-gen4-20261211/`](https://github.com/mattbelli/cmp-llm-lab/tree/main/results/s8030-gen4-20261211) in `cmp-llm-lab`.

### Available Weight Presets (`WEIGHT_PRESET` in `.env`)

All presets share the same Docker image and reuse already-downloaded shards when switching:

| `WEIGHT_PRESET` | Mix (`MXFP4 / t3 / 2.5d3`) | Overall KL | Code / Tech / **Prose KL** | GPU KV (`@ 524K`) | Best For |
|---|---|---:|---:|---|---|
| **`hyb6mx-14t3`** *(default)* | `6 / 14 / 20` | **`0.0307`** | `0.0054 / 0.0145 /` **`0.0777`** | `1.99 GiB` (`1.05M` tok, `2.00×`) | **Best overall & prose quality** (`159/164` HumanEval) |
| `hyb6mx-dropL35` | `6 / 10 / 24` | `0.0324` | `0.0059 / 0.0153 / 0.0816` | **`2.69 GiB` (`1.42M` tok, `2.71×`)** | **Maximum KV capacity** while still beating `r1-fitq33` |
| `r1-fitq33` *(v2)* | `7 / 6 / 27` | `0.0325` | `0.0062 / 0.0154 / 0.0816` | `2.56 GiB` (`1.34M` tok, `2.56×`) | Single custom HF repo (`...-FITQ-3.0bpw-3x80GB`) |
| `all40-t3` | `0 / 40 / 0` | `0.0359` | **`0.0051`** `/ 0.0158 / 0.0935` | `2.33 GiB` (`1.23M` tok, `2.35×`) | Single pure `3.0 bpw` repo (`...-FITQ-3.0bpw`, minimal official pull) |
| `r1-all-tc` *(v1 A4NX)* | `7 / 6 / 27` A4NX | `0.0378` | `0.0075 / 0.0187 / 0.0936` | `2.56 GiB` (`1.34M` tok, `2.56×`) | Legacy v1 A4NX compatibility (`WEIGHT_FORMAT=a4nx`) |

See [docs/benchmarks.md](docs/benchmarks.md) for the full 6-round shootout and historical progression from stock `mul1` (`0.0453`) → v1 A4NX (`0.0378`) → v2 `r1-fitq33` (`0.0325`) → v3 `hyb6mx-14t3` (`0.0307`).

## Quick Start

```bash
git clone https://github.com/mattbelli/ds41-flash-3x80gb
cd ds41-flash-3x80gb
cp .env.example .env
# Edit .env and set MODELS_DIR to a fast NVMe path with ~410 GiB free
# (Default WEIGHT_PRESET=hyb6mx-14t3; also supports hyb6mx-dropL35, r1-fitq33, all40-t3, r1-all-tc)
# (Optional: set HF_TOKEN in .env for higher Hugging Face download rate limits)

./tools/download.sh     # ~398 GiB total: 34 FITQ shards + official FP8/6xMXFP4 + official Engram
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
  - **Will NOT fit on 3× 64 GB or 64/40/64 GB cards** — weights + runtime buffers take `72.11 GiB` per card in TP3 (`hyb6mx-14t3`). For 64/40/64 GB cards, see [AlexBrandes/cmp170hx-deepseek-v41-flash](https://github.com/AlexBrandes/cmp170hx-deepseek-v41-flash) (`2.2bpw` PP3).
- **PCIe P2P strongly recommended** for TP3 (run `./tools/p2p_check.sh` to verify links and P2P). Our test box runs **PCIe Gen4** x16/x16/x4 with P2P enabled (`P2P=1`); before the 2026-12-11 board swap it ran PCIe Gen3 x16/x16/x4, which measured 1.5–29.9% lower depending on the workload (see the Gen4 section above). If P2P is unavailable, set `P2P=0` in `.env` (slower all-reduces).
- **Linux x86-64**, NVIDIA driver supporting CUDA 13 + P2P, Docker + NVIDIA Container Toolkit, `curl`, `python3`, `bc`.
- **~410 GiB free on fast NVMe SSD** (`hyb6mx-14t3` default):
  - `66.7 GiB`: 14 uniform `3.0 bpw` (`t3`) FITQ 1.0 `SyAv` shards from [Mbelli1/DeepSeek-V4.1-Flash-1017-FITQ-3.0bpw](https://huggingface.co/Mbelli1/DeepSeek-V4.1-Flash-1017-FITQ-3.0bpw) *(hosts all 40/40 `3.0 bpw` layers for custom mix-and-match)*
  - `84.7 GiB`: 20 split `2.5d3.0` FITQ 1.0 `SyAv` shards from [Mbelli1/DeepSeek-V4.1-Flash-1017-FITQ-3.0bpw-3x80GB](https://huggingface.co/Mbelli1/DeepSeek-V4.1-Flash-1017-FITQ-3.0bpw-3x80GB)
  - `57.9 GiB`: official non-expert FP8/MTP/vision + 6 native MXFP4 layers (`9, 24, 25, 26, 28, 29`) + tokenizer
  - `189 GiB`: official Engram tables (shards 47–48, streamed from NVMe during inference)
  - No LibertAI `mul1` download is needed (0 `mul1` layers).
- **64 GB+ host RAM** (128 GB recommended — spare RAM caches Engram rows and holds the `0.904 GiB` pinned vision offload buffer).

## Weight Allocation (`hyb6mx-14t3`, ~3.02 bpw avg routed experts)

| Layers | Count | Format | Effective bpw | Role |
|---|---:|---|---:|---|
| `9, 24, 25, 26, 28, 29` | 6 | **Native MXFP4** (original) | `4.25` | Highest-sensitivity middle layers + `L09` early-layer prose anchor |
| `21, 22, 23, 27, 30–39` | 14 | **FITQ 1.0 `SyAv` `t3`** (`keep=128`) | `3.00` | Upper-half + top-gain routed layers (`-0.0039` prose KL & `+1` HumanEval vs v2) |
| `0–8, 10–20` | 20 | **FITQ 1.0 `SyAv` `t2p5dt3`** (`w1/w3 @ 2.5`, `w2 @ 3.0`) | `2.67` | Lower-half layers (`keep=512` gate/up, `keep=128` down) |
| MTP / DSpark drafter (`40–42`) | 3 | **Native MXFP4** (original) | `4.25` | Full drafter fidelity for high speculative acceptance |
| Dense (attn, MLA, indexer, shared, head) | all | **Native FP8** (original, 32×32 UE8M0) | `8.0+` | Untouched official dense weights |
| Vision tower & aligner | — | **BF16** (host-offloaded) | `16.0` | `0 B` VRAM at rest; uploaded per image request |

Total checkpoint size on disk (excluding 189 GiB Engram): **`209.2 GiB` (`224.6 GB`)** (`+1.73 GiB` vs v2).

## Encoding Methods & Our Optimizations on Top of `Morrowmake/fitq`

All **40/40** `t3` (`3.0 bpw`) and **27** `t2p5dt3` (`2.5d3.0`) FITQ routed-expert shards were encoded directly from DeepSeek's original `MXFP4` (`E2M1 + E8M0`) weights (never re-quantized from `mul1` or A4NX) using **Morrowmake's official FITQ 1.0 converter** ([`Morrowmake/fitq`](https://github.com/Morrowmake/fitq) `ab9047b`) as our mathematical foundation, plus **strictly lossless / bit-exact engineering and CUDA kernel optimizations we built on top** (all included in [`encode/fitq/`](encode/fitq/), [`encode/fitq/fitq_upstream_speedups.patch`](encode/fitq/fitq_upstream_speedups.patch), and [`encode/README.md`](encode/README.md)):

### Encoding Pipeline (Built on `Morrowmake/fitq` 1.0 `SyAv`)
1. **Two-sided Fisher `H_out` (all 40 layers, `1h 03m` across 3× 80 GB cards):** Computed over `128` rows of a broad 6-domain calibration corpus (`calib-v2`: code, prose/books, wiki/tech, math/reasoning, multilingual, web — zero 12-word overlap with our 40-text KL suite) via `fitq.convert.hout` (`--experts grouped_seq`, clamped SwiGLU `limit=10.0`, `--sums split`, `--row-chunk off`, deterministic cuBLAS), then extracted into compact `1.78 GiB/layer` `experts-L<LL>.pt` files (bitrate-independent).
2. **Routed-blend `H_in` (all 40 layers, `524,288` tokens/layer):** Captured `256` rows (`33` call chunks, `~5.1 GiB`/layer) of exact hidden states and top-6 routing `(x, topk_ids, topk_weights)` through the original MXFP4 trunk, combined per expert via `expert_hessians(..., mode="blend", eps=0.01, N=2*D)`.
3. **Full `1x` two-sided block LDLQ + `SyAv` trellis search (no quality shortcuts):** Randomized Hadamard Transform (`max_block_in=128, max_block_out=128`) with pinned shared `gate_up` input signs (`suh`). All 40 `t3` layers encoded at `kS=12, keep=128`; all 27 `t2p5dt3` layers encoded at full official `1x` effort (`t2p5` `kS=10, keep=512` on gate/up; `t3` `kS=12, keep=128` on down). For the 27 layers upgraded `t2p5dt3 → t3`, `--gate-up-only` + `--reuse-down` re-encoded only `w1/w3` and merged the bit-exact `w2` (`down_proj`) tensors (`rt_decode_max_rel <= 2.904e-7`, byte-identical to full encode).
4. **Zero-VRAM output sign + scale packing:** `svh[col] = copysign(fp16(s_row[col]), out_signs[col])` encodes both the pre-H128 rotated scale `|svh|` and the post-H128 output sign flip `sign(svh)` inside the existing FP16 `svh` tensor (`+0.000 MiB` VRAM delta vs A4NX, marker `0x46495451 = 1179210833`).
5. **Verification gates:** Normative round-trip decode checked on every block (`rt_max <= 2.904e-7`), all `40 × 384 = 15,360` `t3` experts and `27 × 384 = 10,368` `t2p5dt3` experts passed verification (`0` bad experts), all `88/88` served `sm_80` FITQ `cb=5` kernels compiled with `0` spill bytes, and standalone 1-card GPU rank-checks passed `10/10` on both `key=262` (`t3`) and `key=357` (`t2p5dt3`).

### What We Added on Top of `Morrowmake/fitq` (Strictly Lossless / Bit-Exact Speedups)

| Hardware (`2.5d3.0`, 16-exp block, full `keep=512/128`) | Stock `Morrowmake/fitq` | With Our Optimizations | Speedup | Verified Parity (`proxy2_gu` / `ho_exp` / `rt_max`) |
|---|---:|---:|---:|---|
| **80 GB `sm_80` (`--expert-chunk 16`)** | `264.6 s` (`~1h 45m`/L) | **`183.5 s`** (`1h 04m–1h 13m`/L) | **`1.44×`** | `0.015347` vs `0.015348` / `0.30048` vs `0.30050` / `1.17e-7` |
| **Tesla V100-SXM2 (`sm_70`, `--expert-chunk 16`)** | `530.0 s` (`~3h 32m`/L) | **`283.6 s`** (`~1h 53m`/L) | **`1.87×`** | `0.015345` vs `0.015348` / `0.30066` vs `0.30050` / `1.17e-7` |

- **13× host-RAM cut in `deepseek_v41.py` (`108.8 → 8.32 GiB`/rank):** Packed GPU-LUT BF16 MXFP4 dequantization (`8.08 s/layer`, bit-exact `torch.equal == True`).
- **Bit-exact `pmfast32.cu` register-spill elimination (`1.92×` V100 `t2p5`, `1.59×` V100 `t3`, `1.23×` `sm_80` `t2p5`, `1.16×` `sm_80` `t3`):** Eliminated `160 B / 596 B` (`sm_70`) and `100 B / 292 B` (`sm_80`) local-memory spills in `syav_fwd_2b`, added `KS=10`/`KS=12` uniform SMEM broadcast + direct multi-entry passes, removed inner-loop `volatile`, and added adaptive `BUF=1024/2048` + 4-block/SM `NT=256` launch (`BIT_EXACT=True` vs `pm_viterbi`).
- **Exact linear-algebra, FWHT & bit-exact `down_proj` reuse:** `solve_triangular(cholesky(H.flip(0,1)), I).flip(0,1)` `hinv_chol` (`4.25e-14` rel err, `~2×`), batched 3D `Hop` (`5.2×`), vectorized wavefront BMM, FP64 FWHT rotations, V100 FP16→FP32 Tensor Core Gram (`6.37×`), and lossless `--gate-up-only` + `--reuse-down` (`t2p5dt3 → t3` ~1.5× faster).

## Reasoning & Thinking Control

Thinking is enabled by default in DeepSeek-V4.1-Flash's chat template:
- Turn off thinking: `"chat_template_kwargs": {"enable_thinking": false}`
- Control effort: top-level `"reasoning_effort"` (`none`, `low`, `high`, `xhigh`, `max`).

## Repository Layout

| Path | Description |
|---|---|
| [`docker/Dockerfile`](docker/Dockerfile), [`docker/build.sh`](docker/build.sh) | Reproducible source build from pinned upstream commits + TP3/MXFP4/A4NX + FITQ 1.0 `SyAv` (`cb=5`) extensions |
| [`patches/`](patches/) | Anchored patch scripts & CUDA kernel sources (`tp3`, `mxfix`, `fair`, `opt1`, `opt3`, `a4nx` + `patch_moe_prefill_fitq.py` / `patch_exl3_fitq.py`) |
| [`tools/`](tools/) | `download.sh`, `fetch_official_tensors.py`, `make_hybrid.py` (multi-preset: `hyb6mx-14t3`, `hyb6mx-dropL35`, `r1-fitq33`, `all40-t3`, `r1-all-tc`), `quantization_config.json`, `smoke.py`, `p2p_check.sh` |
| [`encode/`](encode/) | Full FITQ 1.0 `SyAv` two-sided pipeline + bit-exact `fitq_upstream_speedups.patch` ([`encode/fitq/`](encode/fitq/)) and legacy A4NX scripts ([`encode/README.md`](encode/README.md)) |
| [`docs/architecture.md`](docs/architecture.md) | Deep dive into TP3 padding, FITQ `cb=5` (`keys 261/262/357`) & `svh` packing, MXFP4 determinism/fast-decode, and fair scheduling |
| [`docs/benchmarks.md`](docs/benchmarks.md) | Full 6-round shootout (`hyb6mx-14t3` → `all40-t3`), 4-stage FITQ progression, HumanEval, speed, stability, and PCIe Gen3 → Gen4 link-upgrade deltas |
| [`NOTICE.md`](NOTICE.md) | Complete upstream credits, pinned SHAs, and licences (MIT / Apache-2.0 / AGPL-3.0-only) |

## Acknowledgements

This recipe stands on the shoulders of the CMP 170HX and vLLM open-source community — especially **Morrowmake** (`fitq` 1.0 `SyAv` codebook & two-sided Fisher converter, plus `vllm-cmp170hx` / `dsv4_moe` MXFP4 decode and copy-engine all-reduce), **Alex Brandes** (A4NX codebook, encoder, and `sm_80` INT8 Tensor Core MoE kernel framework), **GNmac-lab** (the 4-card CMP 170HX vLLM patch stack), **Curtis White** (hybrid FP8+EXL3 checkpoint layout), **zebgop-ops**, **kaka86mm**, **HalfVulpes**, **vcruz305** (`vllm-exl3`), **turboderp** (`exllamav3`), **FlashInfer**, and **DeepSeek**. See [NOTICE.md](NOTICE.md) for every exact commit and licence.
