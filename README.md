# DeepSeek-V4.1-Flash-1017 on 3× 80 GB CMP 170HX (TP3, All-Tensor-Core R1)

Serve [DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) on **three 80 GB unlocked/flashed NVIDIA CMP 170HX cards** in **Tensor Parallel 3 (TP3)** with an OpenAI-compatible API: **524,288-token context**, tool calls, reasoning, multimodal image input, DSpark speculative decoding (`N=5`), NVMe-streamed Engram tables, and **bit-exact run-to-run repeatability**.

Every routed-expert layer runs on Tensor Cores (**0 `mul1` layers**):
- **7 native MXFP4 layers** (`L9, 24, 25, 26, 28, 29, 35`) — exact original 4.25 bpw weights on the 7 highest-sensitivity layers, served by a custom sm_80 weight-streaming fast-decode kernel (`M ≤ 32`) and a deterministic data-parallel Marlin kernel (`M > 32`).
- **6 uniform A4NX 3.0 bpw layers** (`L22, 27, 36, 37, 38, 39`) — INT8 Tensor Core trellis weights.
- **27 split-projection A4NX `2.5d3.0` layers** (`L0–8, 10–21, 23, 30–34`) — **2.5 bpw on gate/up (`w1`/`w3`), 3.0 bpw on down (`w2`)** (`2.67 bpw` effective) via our `ext-mix` A4NX kernel family (`key 229`).
- **Dense weights & LM head:** kept at **original native FP8** (not re-quantized).
- **DSpark MTP drafter:** kept at **original native MXFP4**.
- **Vision tower:** BF16 offloaded to pinned host RAM (`0.904 GiB`/card freed) and uploaded on demand for image calls.

## Headline Results

Measured on **3× 80 GB CMP 170HX** flashed/unlocked (`sm_80`; `126 / 122 / 110 SMs`, `300 W` power limit, `1605 MHz` max core / `1512 MHz` mem; 2× PCIe Gen3 x16 + 1× Gen3 x4, P2P enabled) on an AMD EPYC 7V12 host *(note: stock 74-SM / 170–180 W CMP 170HX cards will score lower in proportion to SM count and memory/core clocks)*:

| Metric | Value | Notes |
|---|---:|---|
| **KL vs official API** (40 texts, 13,753 pos) | **`0.0378`** | Top-1 agreement **`96.3%`** (`code 98.9%`, `prose 92.9%`, `tech 96.5%`) |
| **Run-to-run repeatability** (A vs B) | **`+0.000000`** | Bit-exact (`DSV41_MXFP4_DET=1`) |
| **HumanEval** (164 problems, greedy) | **`96.34%`** | `158/164` passed, `383.7 tok/s` aggregate |
| **Decode 1 user** (MIA: structured / code / prose) | **`375.3 / 283.6 / 188.6 tok/s`** | Labbench 400-tok: **`376.3 / 352.9 / 190.7 tok/s`** |
| **Decode 4 users** (MIA aggregate: struct / code / prose) | **`644.6 / 387.4 / 380.1 tok/s`** | Per-user median: **`183.5 / 138.8 / 103.9 tok/s`** |
| **Prefill 50K cold** (median of 3) | **`2,000 tok/s`** | `1982 / 2000 / 2003 tok/s` |
| **Mixed 1 decode + 50K prefill** (`mixtest`) | **`110.7 tok/s`** decode + **`658 tok/s`** read | Max pause `0.28 s`, `9000/9000` tokens, `0` Xids |
| **KV cache capacity** | **`1,344,302 tokens`** | `2.56×` concurrency at full **524,288** context (`71.53 GiB` weights + `2.56 GiB` KV/card) |
| **Multimodal image check** | **Pass (`0.42 s`)** | Host-offloaded BF16 vision tower + aligner |

See [docs/benchmarks.md](docs/benchmarks.md) for full tables and comparisons against `2.2bpw` PP3 and `mul1` baselines.

## Quick Start

```bash
git clone https://github.com/mattbelli/ds41-flash-3x80gb
cd ds41-flash-3x80gb
cp .env.example .env
# Edit .env and set MODELS_DIR to a fast NVMe path with ~410 GiB free
# (Optional: set HF_TOKEN in .env for higher Hugging Face download rate limits)

./tools/download.sh     # ~396 GiB total: 33 A4NX shards + official FP8/7xMXFP4 + official Engram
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
  - `142.9 GiB`: 33 custom A4NX shards from [Mbelli1/DeepSeek-V4.1-Flash-1017-A4NX-3.0bpw-3x80GB](https://huggingface.co/Mbelli1/DeepSeek-V4.1-Flash-1017-A4NX-3.0bpw-3x80GB)
  - `64.6 GiB`: official non-expert FP8/MTP/vision + 7 native MXFP4 layers (`9, 24, 25, 26, 28, 29, 35`) + tokenizer
  - `189 GiB`: official Engram tables (shards 47–48, streamed from NVMe during inference)
  - No LibertAI `mul1` download is needed (0 `mul1` layers).
- **64 GB+ host RAM** (128 GB recommended — spare RAM caches Engram rows and holds the `0.904 GiB` pinned vision offload buffer).

## Weight Allocation (`r1-all-tc`, ~2.99 bpw avg routed experts)

| Layers | Count | Format | Effective bpw | Role |
|---|---:|---|---:|---|
| `9, 24, 25, 26, 28, 29, 35` | 7 | **Native MXFP4** (original) | `4.25` | Highest-sensitivity routed layers (zero re-quantization loss) |
| `22, 27, 36, 37, 38, 39` | 6 | **A4NX `3.0`** | `3.00` | Secondary sensitive & late layers |
| `0–8, 10–21, 23, 30–34` | 27 | **A4NX `2.5d3.0`** (`w1/w3 @ 2.5`, `w2 @ 3.0`) | `2.67` | Remaining layers — extra half-bit on `w2` cuts expert error ~15–23% |
| MTP / DSpark drafter (`40–42`) | 3 | **Native MXFP4** (original) | `4.25` | Full drafter fidelity for high speculative acceptance |
| Dense (attn, MLA, indexer, shared, head) | all | **Native FP8** (original, 32×32 UE8M0) | `8.0+` | Untouched official dense weights |
| Vision tower & aligner | — | **BF16** (host-offloaded) | `16.0` | `0 B` VRAM at rest; uploaded per image request |

Total checkpoint size on disk (excluding 189 GiB Engram): **`207.45 GiB` (`222.75 GB`)**.

## Reasoning & Thinking Control

Thinking is enabled by default in DeepSeek-V4.1-Flash's chat template:
- Turn off thinking: `"chat_template_kwargs": {"enable_thinking": false}`
- Control effort: top-level `"reasoning_effort"` (`none`, `low`, `high`, `xhigh`, `max`).

## Repository Layout

| Path | Description |
|---|---|
| [`docker/Dockerfile`](docker/Dockerfile), [`docker/build.sh`](docker/build.sh) | Reproducible source build from pinned upstream commits + all TP3/MXFP4/A4NX extensions |
| [`patches/`](patches/) | Anchored patch scripts & CUDA kernel sources (`tp3`, `mxfix`, `fair`, `opt1`, `opt3`, `a4nx`) |
| [`tools/`](tools/) | `download.sh`, `fetch_official_tensors.py`, `make_hybrid.py`, `quantization_config.json`, `smoke.py`, `p2p_check.sh` |
| [`encode/`](encode/) | Deterministic real-Hessian A4NX encoder scripts (`a4nx_encode_real.py`, `q4n_det.py`, `check_layer.py`, `assemble_layer.py`) |
| [`docs/architecture.md`](docs/architecture.md) | Deep dive into TP3 padding, `2.5d3.0` A4NX key `229`, MXFP4 determinism/fast-decode, and fair scheduling |
| [`docs/benchmarks.md`](docs/benchmarks.md) | Full measured quality, speed, concurrency, and stability tables |
| [`NOTICE.md`](NOTICE.md) | Complete upstream credits, pinned SHAs, and licences (MIT / Apache-2.0 / AGPL-3.0-only) |

## Acknowledgements

This recipe stands on the shoulders of the CMP 170HX and vLLM open-source community — especially **Alex Brandes** (A4NX codebook, encoder, and sm_80 INT8 Tensor Core MoE kernels), **GNmac-lab** (the 4-card CMP 170HX vLLM patch stack), **Morrowmake** (`vllm-cmp170hx` / `dsv4_moe` MXFP4 decode and copy-engine all-reduce), **Curtis White** (hybrid FP8+EXL3 checkpoint layout), **zebgop-ops**, **kaka86mm**, **HalfVulpes**, **vcruz305** (`vllm-exl3`), **turboderp** (`exllamav3`), **FlashInfer**, and **DeepSeek**. See [NOTICE.md](NOTICE.md) for every exact commit and licence.
