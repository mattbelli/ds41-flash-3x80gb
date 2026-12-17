# DeepSeek-V4.1-Flash on 3× 80 GB CMP 170HX / A100 PCIe (TP3, v5)

Serve [DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) (and compatible [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) FITQ 1.0 hybrids) on **three 80 GB `sm_80` cards** (unlocked/flashed NVIDIA CMP 170HX or A100 80GB PCIe) in **Tensor Parallel 3 (TP3)** with an OpenAI-compatible API: **524,288-token context**, tool calls, reasoning, multimodal image input, DSpark speculative decoding (`N=5`) with Gen4-calibrated adaptive depth, NVMe-streamed Engram tables, optional **CPU RAM KV cache offloading**, and **bit-exact run-to-run repeatability**.

**v5 (standalone FITQ 1.0 ABI v2, zero A4NX runtime)** replaces the legacy `_a4nx_ds41_C` extension and `a4nx` runtime ties with a clean, standalone **`_fitq_sm80_C.so`** CUDA extension built on top of the vLLM `0.35.0` V2 engine (`kprinssu/vllm-170hx` `e08c147b9` + Morrowmake `vllm-sm80` `8b9ac040c` + `csrc_ext/` + `overlay/`, 100% Apache-2.0 / MIT):
- **Full FITQ 1.0 coverage:** all 7 codes (**`t2`, `t2p5`, `t3`, `t3p5`, `t4`, `t5`, `t6`**) plus mixed gate/up vs down projections (`t2p5dt3`), and input Hadamard sizes **`rot_in ∈ {128, 256, 512, 1024}`** (`rot_out=128`) across `I ∈ {512, 640, 768}`.
- **Lower VRAM & faster MoE kernels:** workspace shrinks from **`552.4 → 250.0 MiB/card`** at TP3 `I=768` (**`-302.4 MiB/card`** saved unconditionally), auto-detected shared `gate_up` `suh` deduplication (`FITQ_DEDUP_SUH=1`) frees **`7.49 MiB/layer`** (up to `~255 MiB/card` across 34 FITQ layers) and removes duplicate operand staging, and all **`126/126` `i8` GEMMs** (`≤ 128` regs) + **`26/26` core kernels** compile with **0 register spills**. Single-layer `L00` (`t2p5dt3`, L2-flushed, `I=768`) runs **`1.03–1.19×` faster** than legacy `_a4nx_ds41_C` (`1.162×` at `rows=1`, `1.191×` at `rows=2048`), with exact `FORMAT.md §9.2` FP32→INT8 activation quantization.
- **Direct `.fitq` streaming importer & runtime fixes:** [`tools/import_fitq_shards.py`](tools/import_fitq_shards.py) streams selected layers over HTTP Range from any FITQ 1.0 `.fitq` container with SHA-256 verification; `DSV41_FAIR_CHUNK` defaults to **`1024`** (up from `256`); plain-tensor loading is batched; CPU KV offload pins in serialized `256 MiB` chunks (fixing `nvidia-open` pinning contention); and `mxfp4_fast` zeros masked adaptive-depth outputs after activation.
- **No A4NX runtime:** `csrc_ext/a4nx/`, `a4nx_fitq.py`, and the legacy v1 `r1-all-tc` preset (`codebook 4`) have been removed. Existing 1017 FITQ 1.0 shards that store the `0x46495451` marker under a `.a4nx` tensor suffix remain accepted automatically (read-only alias), alongside canonical `.fitq` shards.

The default downloadable 1017 checkpoint remains **`hyb6mx-14t3`** (**KL `0.0307`**, **HumanEval `159/164` (`96.95%`)**). Prefer extra GPU KV headroom (`hyb6mx-dropL35`) or a single custom HF repo (`r1-fitq33`, `all40-t3`)? Switch presets with one line in `.env` (`WEIGHT_PRESET=...`).

Every routed-expert layer runs on Tensor Cores (**0 `mul1` layers**):
- **6 native MXFP4 layers** (`L9, 24, 25, 26, 28, 29`) — exact original `4.25 bpw` weights on the 6 core sensitivity/prose-anchor layers, served by our `sm_80` weight-streaming fast-decode kernel (`M ≤ 32`, `_dsv41_mxfp4_fast_C`) and deterministic data-parallel Marlin kernel (`M > 32`, `_mxfix_C`).
- **14 uniform FITQ 1.0 `SyAv` `t3` (`3.0 bpw`) layers** (`L21, 22, 23, 27, 30–39`) — INT8 Tensor Core `L=32` tail-biting trellis weights (`_fitq_sm80_C`, ABI v2, 0 `i8` spills).
- **20 split-projection FITQ 1.0 `SyAv` `t2p5dt3` (`2.5d3.0`) layers** (`L0–8, 10–20`) — **2.5 bpw (`t2p5`) on gate/up (`w1`/`w3`), 3.0 bpw (`t3`) on down (`w2`)** (`2.67 bpw` effective, `_fitq_sm80_C`).
- **Dense weights & LM head:** kept at **original native FP8** via 1.004 B/param `PackedFp8GemvMxfp8LinearMethod` (`VLLM_DSV41_MXFP8_LINEAR_MODE=fp8_gemv`).
- **DSpark MTP drafter:** kept at **original native MXFP4**, with `cap_drafts`-verified adaptive depth.
- **Vision tower:** BF16 offloaded to pinned host RAM (`0.904 GiB`/card freed, `0 B` GPU VRAM at rest) and uploaded on demand for image calls.

## Headline Results (V2 Engine)

Measured on **3× NVIDIA GA100 flashed/unlocked to A100 80GB PCIe** (`10de:20b5`, `81,920 MiB`, VBIOS `92.00.A0.00.03`; `sm_80`, `126 / 122 / 110 SMs`, `300 W` power limit, `1605 MHz` max core / `1512 MHz` mem; PCIe **Gen4** Tyan `S8030GM2NE`, x16/x16/x4, **P2P enabled**) on an AMD EPYC 7V12 host *(stock 74-SM / 170–180 W CMP 170HX cards will score lower in proportion to SM count and clocks)*. `0` volatile ECC errors, `0` NVRM Xids.

### v5 Standalone FITQ 1.0 Kernel Gains (`_fitq_sm80_C` ABI v2 vs Legacy `_a4nx_ds41_C`)

Direct L2-flushed single-layer MoE comparison on real `L00` (`t2p5dt3` H128, `I=768`, TP3, uniform routing, A100 80GB):

| Metric / Batch (`L00`, `I=768`) | Legacy `_a4nx_ds41_C` (v4) | **Standalone `_fitq_sm80_C` (v5)** | Delta |
|---|---:|---:|---:|
| Workspace VRAM (`FITQ_PREFILL_ROWS=2048`) | `552.4 MiB` | **`250.0 MiB`** | **`−302.4 MiB/card`** |
| Shared `gate_up` `suh` dedup (`FITQ_DEDUP_SUH=1`) | — | Auto per layer | **`−7.49 MiB/layer`** |
| `rows=1` (decode) | `0.088 ms` | **`0.076 ms`** | **`1.162×`** (`max_diff=0.0`) |
| `rows=8` (decode) | `0.203 ms` | **`0.182 ms`** | **`1.112×`** |
| `rows=1024` (prefill) | `1.696 ms` | **`1.506 ms`** | **`1.126×`** |
| `rows=2048` (prefill) | `2.391 ms` | **`2.007 ms`** | **`1.191×`** |

### DeepSeek-V4.1-Flash-1017 Baseline (`hyb6mx-14t3`, v4 Measured)

*The full-model 1017 `hyb6mx-14t3` suite below was measured on the v4 V2 engine (`prod-20261212`) and was not re-run on v5. On v5, the same checkpoint keeps the identical V2/all-reduce/MXFP4 path while picking up the `_fitq_sm80_C` speedup above, `−302.4 MiB/card` workspace, `−7.49 MiB/layer` on layers with identical `gate_up` `suh` (up to `~0.54 GiB/card` total = `~164K` extra BF16 GPU KV tokens), and `DSV41_FAIR_CHUNK=1024`.*

| Benchmark (`hyb6mx-14t3`, `KV_OFFLOAD_GB=32`) | **v4 (V2, Gen4 `S8030`)** | Legacy v3 (V1, Gen3 `H11SSL`) | Notes |
|---|---:|---:|---|
| **1-user structured** (`labbench-1u`, median/3) | **`399.1 tok/s`** | `374.4 tok/s` | Runs `399.0 / 399.3 / 399.1`; MIA `395.2 tok/s` (`15.07 ms`) |
| **1-user code** (`labbench-1u`, median/3) | **`370.1 tok/s`** | `332.2 tok/s` | Runs `344.2 / 370.2 / 370.1`; MIA `267.1 tok/s` (`15.34 ms`) |
| **1-user prose** (`labbench-1u`, median/3) | **`205.2 tok/s`** | `189.7 tok/s` | Runs `205.1 / 205.2 / 205.2`; MIA `204.0 tok/s` (`15.16 ms`) |
| **4-user structured** (MIA, per-user / agg) | **`246.4` / `808.8 tok/s`** | `190.1` / `673.8 tok/s` | `6.04 ms/step` |
| **4-user code** (MIA, per-user / agg) | **`192.1` / `318.5 tok/s`** | `142.7` / `296.6 tok/s` | `6.12 ms/step` |
| **4-user prose** (MIA, per-user / agg) | **`114.6` / `411.7 tok/s`** | `101.8` / `371.1 tok/s` | `6.48 ms/step` |
| **Sampled `temp=1.0`** (prose / agent, `>14K` tok) | **`121.9` / `170.3 tok/s`** | — | `0` anomalies; `+15.0%` / `+10.3%` vs Gen3 depth curve |
| **50K cold prefill** (`war-and-peace`, median/3) | **`4,318 tok/s`** (`11.53–11.59 s`) | `1,799 tok/s` (`27.81 s`) | **`2.40×`** faster (`3,325 tok/s` V2 on Gen3 → `4,318` Gen4) |
| **Memory & KV capacity** (`gmu=0.968`, BF16 KV) | **`72.0 GiB` + `631K` GPU KV** | `72.11 GiB` + `1.05M` FP8 KV | `2.09 GiB` BF16 GPU KV (`1.20×` @ 524K) + optional `KV_OFFLOAD_GB=32` (~10M CPU KV) |
| **Smoke & multimodal (`tools/smoke.py`)** | **`3/3 PASS`** | `3/3 PASS` | Chat + tool call + `64×64` PNG (host-offloaded BF16 vision) |

*50K cold prefill (`4,318 tok/s`) was measured on the identical V2 prefill path (`prod-20261209`, runs `3,459 / 4,340 / 4,318`). See [docs/benchmarks.md](docs/benchmarks.md) for the apples-to-apples PCIe Gen3 → Gen4 link-upgrade delta table (`+7.9%` 1u structured, `+20–28%` 4u per-user, `+29.9%` 50K prefill) and why fitting the 12× `0201` capacitors on the remaining x4 card is projected at `~5,400–5,900 tok/s` 50K prefill.*

### Quality & Checkpoint Presets (`WEIGHT_PRESET` in `.env`, 1017)

Checkpoint quality & HumanEval were measured against the official DeepSeek-V4.1-Flash-1017 API (40 texts, `13,753` positions, `vllm_agree.py --k 100`) on the v3 Gen3 engine (identical weights). All presets share the same v5 Docker image and reuse downloaded shards when switching:

| `WEIGHT_PRESET` | Mix (`MXFP4 / t3 / 2.5d3`) | Overall KL | Code / Tech / **Prose KL** | HumanEval | Best For |
|---|---|---:|---:|---:|---|
| **`hyb6mx-14t3`** *(default)* | `6 / 14 / 20` | **`0.0307`** | `0.0054 / 0.0145 /` **`0.0777`** | **`96.95%` (`159/164`)** | **Best overall & prose quality** (`+0.000000` repeatability) |
| `hyb6mx-dropL35` | `6 / 10 / 24` | `0.0324` | `0.0059 / 0.0153 / 0.0816` | — | **Extra GPU KV headroom** (`-0.70 GiB`/card) while beating `r1-fitq33` |
| `r1-fitq33` | `7 / 6 / 27` | `0.0325` | `0.0062 / 0.0154 / 0.0816` | `96.34%` (`158/164`) | Single custom HF repo (`...-FITQ-3.0bpw-3x80GB`) |
| `all40-t3` | `0 / 40 / 0` | `0.0359` | **`0.0051`** `/ 0.0158 / 0.0935` | — | Single pure `3.0 bpw` repo (`...-FITQ-3.0bpw`, minimal official pull) |

*Legacy v1 A4NX (`r1-all-tc`, KL `0.0378`) is no longer supported in v5. See [docs/benchmarks.md](docs/benchmarks.md) for the full 6-round shootout, historical progression from stock `mul1` (`0.0453`) → v1 A4NX (`0.0378`) → `r1-fitq33` (`0.0325`) → `hyb6mx-14t3` (`0.0307`), and full **DeepSeek-V4.1-Flash-1214** qualification numbers.*

### DeepSeek-V4.1-Flash-1214 & FITQ `t3` (`rot_in=1024`) Qualification *(Optional +2× V100 Sidecar Rig)*

Because `_fitq_sm80_C` supports arbitrary FITQ 1.0 `.fitq` containers (including `rot_in=1024` Hadamard rotations) without custom patches, v5 was also qualified end-to-end on **DeepSeek-V4.1-Flash-1214** against the official 1214 API (40 texts, `13,890` positions, `vllm_agree.py --path prompt --k 100`, `DSV41_FAIR_CHUNK=1024`, `gmu=0.965`). **Note:** the high-MXFP4 mixes below (`27–40` MXFP4 layers) exceed pure 3× 80 GB VRAM and were run on our expanded **3× A100 80GB + 2× V100-SXM2-32GB sidecar** host (0 CPU experts; sidecar hooks live in the lab repo, not this 3× 80 GB recipe):

| 1214 Mix *(3× A100 + 2× V100 sidecar)* | Engine | Overall KL *(ref NLL `0.1753`)* | Top-1 | BF16 GPU KV (`@ 524K`) | `c=4` Agg Decode |
|---|---|---:|---:|---|---:|
| `40 MXFP4` *(reference)* | v4/v5 | `0.00823` | `98.2%` | — | — |
| `32 MXFP4 + 8 t3 (H1024)` *(131K ctx)* | **v5** | **`0.00914`** | `98.0%` | `0.91 GiB` (`208,721` tok @ 131K) | — |
| `32 MXFP4 + 8 t2p5dt3 (H128)` | v4 (`a4nx`) | `0.00984` | `97.9%` | `1.86 GiB` (`559,370` tok, `1.07×`) | `243.2 tok/s` |
| `32 MXFP4 + 8 t2p5dt3 (H128)` | **v5** | `0.01041` *(CI straddles 0)* | `98.0%` | **`2.19 GiB` (`660,605` tok, `+101K`)** | **`265.9 tok/s`** |
| **`28 MXFP4 + 12 t3 (H1024)`** | **v5** | **`0.01045`** | `97.9%` | **`3.42 GiB` (`1,032,267` tok, `1.97×`)** | **`261.4 tok/s`** |
| `27 MXFP4 + 13 t3 (H1024)` | **v5** | `0.01091` | `97.9%` | `4.05 GiB` (`1,221,927` tok, `2.33×`) | `247.5 tok/s` |

See [docs/benchmarks.md](docs/benchmarks.md) for the full 1214 breakdown (including per-domain KL, paired bootstrap CIs, `c=1` decode, and prefill speeds).

## Quick Start

```bash
git clone https://github.com/mattbelli/ds41-flash-3x80gb
cd ds41-flash-3x80gb
cp .env.example .env
# Edit .env and set MODELS_DIR to a fast NVMe path with ~410 GiB free
# (Default WEIGHT_PRESET=hyb6mx-14t3; set KV_OFFLOAD_GB=32 on 128 GB+ RAM hosts for ~10M CPU prefix KV)
# (Optional: set HF_TOKEN in .env for higher Hugging Face download rate limits)

./tools/download.sh     # ~398 GiB total: 34 FITQ shards + official FP8/6xMXFP4 + official Engram
./start.sh              # builds v5 V2 image on first run (~30-45 min, CPU-only), boots TP3 engine, waits for /health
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

- **3× 80 GB `sm_80` GPUs** (unlocked/flashed CMP 170HX or A100 80GB PCIe).
  - **Will NOT fit on 3× 64 GB or 64/40/64 GB cards** — weights + runtime buffers take `72.0 GiB` per card in TP3 (`hyb6mx-14t3`). For 64/40/64 GB cards, see [AlexBrandes/cmp170hx-deepseek-v41-flash](https://github.com/AlexBrandes/cmp170hx-deepseek-v41-flash) (`2.2bpw` PP3).
- **PCIe P2P strongly recommended** for TP3 (run `./tools/p2p_check.sh` to verify links and P2P). Our test box runs **PCIe Gen4** x16/x16/x4 with P2P enabled (`P2P=1`). If P2P is unavailable, set `P2P=0` in `.env` (automatically disables `VLLM_CUSTOM_ALLREDUCE_PCIE_P2P` and falls back to non-P2P NCCL).
- **Linux x86-64**, NVIDIA driver supporting CUDA 13 + P2P, Docker + NVIDIA Container Toolkit, `curl`, `python3`, `bc`.
- **~410 GiB free on fast NVMe SSD** (`hyb6mx-14t3` default):
  - `66.7 GiB`: 14 uniform `3.0 bpw` (`t3`) FITQ 1.0 `SyAv` shards from [Mbelli1/DeepSeek-V4.1-Flash-1017-FITQ-3.0bpw](https://huggingface.co/Mbelli1/DeepSeek-V4.1-Flash-1017-FITQ-3.0bpw) *(hosts all 40/40 `3.0 bpw` layers for custom mix-and-match)*
  - `84.7 GiB`: 20 split `2.5d3.0` FITQ 1.0 `SyAv` shards from [Mbelli1/DeepSeek-V4.1-Flash-1017-FITQ-3.0bpw-3x80GB](https://huggingface.co/Mbelli1/DeepSeek-V4.1-Flash-1017-FITQ-3.0bpw-3x80GB)
  - `57.9 GiB`: official non-expert FP8/MTP/vision + 6 native MXFP4 layers (`9, 24, 25, 26, 28, 29`) + tokenizer
  - `189 GiB`: official Engram tables (shards 47–48, streamed from NVMe during inference)
  - No LibertAI `mul1` download is needed (0 `mul1` layers).
- **64 GB+ host RAM** (128 GB recommended — spare RAM caches Engram rows, holds the `0.904 GiB` pinned vision offload buffer, and lets you enable `KV_OFFLOAD_GB=32` for ~10M tokens of CPU prefix KV cache).

## Weight Allocation (`hyb6mx-14t3`, ~3.02 bpw avg routed experts)

| Layers | Count | Format | Effective bpw | Role |
|---|---:|---|---:|---|
| `9, 24, 25, 26, 28, 29` | 6 | **Native MXFP4** (original) | `4.25` | Highest-sensitivity middle layers + `L09` early-layer prose anchor |
| `21, 22, 23, 27, 30–39` | 14 | **FITQ 1.0 `SyAv` `t3`** (`keep=128`) | `3.00` | Upper-half + top-gain routed layers (`-0.0039` prose KL & `+1` HumanEval vs v2) |
| `0–8, 10–20` | 20 | **FITQ 1.0 `SyAv` `t2p5dt3`** (`w1/w3 @ 2.5`, `w2 @ 3.0`) | `2.67` | Lower-half layers (`keep=512` gate/up, `keep=128` down) |
| MTP / DSpark drafter (`40–42`) | 3 | **Native MXFP4** (original) | `4.25` | Full drafter fidelity for high speculative acceptance |
| Dense (attn, MLA, indexer, shared, head) | all | **Native FP8** (original, 32×32 UE8M0) | `8.0+` | Untouched official dense weights (`fp8_gemv` `1.004 B/param`) |
| Vision tower & aligner | — | **BF16** (host-offloaded) | `16.0` | `0 B` VRAM at rest; uploaded per image request |

Total checkpoint size on disk (excluding 189 GiB Engram): **`209.2 GiB` (`224.6 GB`)**.

## Encoding Methods & Our Optimizations on Top of `Morrowmake/fitq`

All **40/40** `t3` (`3.0 bpw`) and **27** `t2p5dt3` (`2.5d3.0`) FITQ routed-expert shards were encoded directly from DeepSeek's original `MXFP4` (`E2M1 + E8M0`) weights (never re-quantized from `mul1` or A4NX) using **Morrowmake's official FITQ 1.0 converter** ([`Morrowmake/fitq`](https://github.com/Morrowmake/fitq) `ab9047b`) plus our **strictly lossless / bit-exact engineering and CUDA kernel speedups** (`1.44×` on `sm_80`, `1.87×` on V100 `sm_70`, all included in [`encode/fitq/`](encode/fitq/), [`encode/fitq/fitq_upstream_speedups.patch`](encode/fitq/fitq_upstream_speedups.patch), and [`encode/README.md`](encode/README.md)):

- **Two-sided Fisher `H_out` + routed-blend `H_in` (all 40 layers):** `128` rows of a 6-domain calibration corpus (`calib-v2`, zero 12-word overlap with our 40-text KL suite) for `H_out` + `256` rows (`524,288` tokens/layer) for `H_in`.
- **Full `1x` two-sided block LDLQ + `SyAv` trellis search:** `kS=12, keep=128` (`t3`) and `kS=10, keep=512` (`t2p5` gate/up) with zero-VRAM `svh` sign-bit packing.
- **Verification gates:** Every expert passed normative round-trip decode (`rt_max <= 2.904e-7`), `0` bad experts across all `15,360` `t3` and `10,368` `t2p5dt3` experts, and `0` register spills across all `126/126` `i8` GEMM and `26/26` core `sm_80` FITQ 1.0 kernels (enforced at Docker build time by `csrc_ext/verify_ext.py`).

## Reasoning & Thinking Control

Thinking is enabled by default in DeepSeek-V4.1-Flash's chat template:
- Turn off thinking: `"chat_template_kwargs": {"enable_thinking": false}`
- Control effort: top-level `"reasoning_effort"` (`none`, `low`, `high`, `xhigh`, `max`).

## Repository Layout

| Path | Description |
|---|---|
| [`docker/Dockerfile`](docker/Dockerfile), [`docker/build.sh`](docker/build.sh), [`docker/verify_base.py`](docker/verify_base.py) | Standalone multi-stage CPU-only source build from pinned `vllm/vllm-openai:v0.35.0`, `kprinssu/vllm-170hx`, `vllm-sm80`, `LMCache 0.5.9`, `csrc_ext/`, and `overlay/` |
| [`csrc_ext/`](csrc_ext/) | Compiled `sm_80` CUDA extensions: `fitq/` (standalone FITQ 1.0 `t2..t6`, `rot_in 128..1024`, ABI v2, 0 `i8` spills), `mxfix/` (deterministic `-DMXFIX_DP` Marlin), `mxfp4fast/` (fast deterministic MXFP4 decode), and `verify_ext.py` |
| [`overlay/`](overlay/) | V2 Python overlay (`vllm/` + `vllm_sm80/`): standalone `fitq/` runtime & `.fitq` reader, batched `exl3/loader.py`, TP3 head/vocab padding, cut-through `ring3`/`kPair`/`CeRing(3)` all-reduce, `fp8_gemv` dense linear, vision host offload, fair prefill/decode chunking, chunked/serialized CPU KV offload pinning, and fixed DSpark `cap_drafts` / `RejectionSampler` adaptive depth |
| [`profiles/`](profiles/) | Tuned TP3 runtime profiles (`a100-tp3-serv-tuning.toml` all-reduce thresholds & Gen4-calibrated `a100-tp3-dspark-depth-policy.json`), bind-mounted read-only by `serve.sh` |
| [`tools/`](tools/) | `download.sh`, `fetch_official_tensors.py`, `import_fitq_shards.py` (HTTP Range `.fitq` streamer), `make_hybrid.py` (multi-preset), `quantization_config.json`, `smoke.py`, `p2p_check.sh` |
| [`encode/`](encode/) | Full FITQ 1.0 `SyAv` two-sided pipeline + bit-exact `fitq_upstream_speedups.patch` ([`encode/fitq/`](encode/fitq/)) and archived legacy A4NX offline scripts ([`encode/README.md`](encode/README.md)) |
| [`docs/architecture.md`](docs/architecture.md) | Deep dive into the v5 V2 engine, standalone FITQ 1.0 ABI v2, TP3 `ring3`/`CeRing(3)`, deterministic MXFP4, `fp8_gemv`, and `cap_drafts` adaptive depth |
| [`docs/benchmarks.md`](docs/benchmarks.md) | v5 FITQ kernel & 1214 qualification numbers, v4 1017 Gen4 benchmarks, `temp=1.0` sampled throughput, Gen3 → Gen4 link-upgrade isolation, 6-round KL shootout, HumanEval, and memory tables |
| [`NOTICE.md`](NOTICE.md) | Complete upstream credits, pinned SHAs, and permissive licences (MIT / Apache-2.0) |

## Acknowledgements

This recipe stands on the shoulders of the CMP 170HX and vLLM open-source community — especially **Morrowmake** (`vllm-sm80`, `fitq` 1.0 `SyAv` codebook & two-sided Fisher converter, `dsv4_moe` MXFP4 decode & copy-engine all-reduce), **kprinssu** (`vllm-170hx` V2 fork & Hagane configs), **Alex Brandes** (original `sm_80` INT8 Tensor Core IMMA MoE kernel template & `vllm-cmp170hx` lineage), **GNmac-lab** (CMP 170HX DS4.1 optimizations), **Curtis White** (hybrid FP8+EXL3 checkpoint layout & hidden-5120 lane shape), **turboderp** (`exllamav3`), **LMCache**, **vLLM**, and **DeepSeek**. See [NOTICE.md](NOTICE.md) for every exact commit and licence.
