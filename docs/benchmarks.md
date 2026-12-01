# Benchmarks & Quality Verification

All measurements below were collected on one host:
- **CPU / RAM:** AMD EPYC 7V12 (64 cores, 1 NUMA node), 128 GB DDR4-3200
- **GPUs:** 3× NVIDIA CMP 170HX unlocked/flashed to 80 GB (`sm_80`; `126 / 122 / 110 SMs`, `300 W` power limit, `1605 MHz` max core / `1512 MHz` mem; 2× PCIe Gen3 x16 + 1× Gen3 x4, P2P enabled)
- **Storage:** NVMe SSD holding both the hybrid checkpoint (`207.45 GiB`) and DeepSeek's Engram tables (`189 GiB`)

## 1. Quality (KL Divergence vs Official DeepSeek-V4.1-Flash API)

Measured via teacher-forced top-100 logprobs (`vllm_agree.py --path prompt --k 100`) on 40 non-overlapping texts (`13,753` positions: 16 code, 12 prose, 12 technical) against official API reference logits (API self-noise ≈ `0.012–0.019`):

| Stack / Checkpoint | Routed Experts | Dense / MTP | Overall KL | Code KL | Prose KL | Tech KL | Top-1 Agree | Repeat Diff |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **Ours: `r1-all-tc` (TP3, 3× 80 GB)** | **7 MXFP4 + 6 A4NX 3.0 + 27 A4NX `2.5d3.0`** | **Native FP8 / MXFP4** | **`0.0378`** | **`0.0075`** | **`0.0936`** | **`0.0187`** | **`96.3%`** | **`0.000000`** |
| Previous P1 (`tp3-opt2`) | 2 MXFP4 (`25,26`) + 38 EXL3 `mul1` (`2–3b`) | Native FP8 / MXFP4 | `0.0420` | `0.0077` | `0.1053` | `0.0206` | `96.1%` | `0.000000` |
| Stock hybrid (no MXFP4) | 40 EXL3 `mul1` (`2–3b`, LibertAI 2.9bpw) | Native FP8 / MXFP4 | `0.0453` | — | — | — | `95.8%` | `0.000000` |
| AlexBrandes `2.2bpw` (PP3 on our 3 cards) | 11 A4NX `2.5` + 29 A4NX `2.0` | INT8 / A4NX `2.0` | `0.1098` | `0.0154` | `0.2799` | `0.0541` | `93.6%` | `0.000000` |

Paired bootstrap (`r1-all-tc` vs previous `tp3-opt2` P1 baseline):
- All 40 texts: `ΔKL = −0.004283` (`95% CI [−0.007524, −0.001351]`)
- Prose (12 texts): `ΔKL = −0.011714` (`95% CI [−0.020057, −0.003517]`)
- Tech (12 texts): `ΔKL = −0.001866` (`95% CI [−0.003125, −0.000532]`)
- Code (16 texts): `ΔKL = −0.000153` (`95% CI [−0.001191, +0.000679]`)

### Task Benchmark (HumanEval)

- **HumanEval** (164 problems, greedy, thinking off): **`158 / 164` (`96.34%`)** in `208.5 s` (`80,005` completion tokens, `383.7 tok/s` aggregate, `122.7 tok/s` median per request).

## 2. Throughput (Speed)

### MIA Decode Protocol (`temperature=0`, thinking off)

| Concurrency | Structured | Code | Prose | Notes |
|---|---:|---:|---:|---|
| **1 user** (median of 5) | **`375.3 tok/s`** (`4.97/5` acc) | **`283.6 tok/s`** (`3.75/5` acc) | **`188.6 tok/s`** (`2.12/5` acc) | `15.9–16.2 ms` per verify step |
| **4 users** (aggregate, median of 3) | **`644.6 tok/s`** (`183.5/u`) | **`387.4 tok/s`** (`138.8/u`) | **`380.1 tok/s`** (`103.9/u`) | `DSV41_DYNK=accept:3,5` |

### Labbench 1-User Decode (400 completion tokens, median of 3)

| Workload | Decode tok/s | E2E tok/s | Median TTFT |
|---|---:|---:|---:|
| Structured | **`376.3`** | `332.1` | `141.0 ms` |
| Code | **`352.9`** | `311.9` | `153.6 ms` |
| Prose | **`190.7`** | `178.5` | `146.5 ms` |

### Prefill & Mixed Workload

- **50K cold prefill** (War and Peace, `50,025` tokens, `cached=0`, 3 runs): **`2,000 tok/s` median** (`1982`, `2000`, `2003 tok/s`; `25.0 s`).
- **Mixed 1 generator + 50K cold reader** (`mixtest 50000 9000`):
  - Generator: `121 tok/s` alone → **`110.7 tok/s`** during the 50K read (`9000/9000` tokens, 0 errors, longest pauses `[0.27, 0.27, 0.28] s`).
  - Reader: **`658 tok/s`** (`75.98 s`).
- **Multimodal image check:** `64×64` PNG uploaded to host-offloaded BF16 vision tower and answered accurately in `0.42 s`.
- **Stability:** `0` `NVRM: Xid` kernel errors across full qualification.

## 3. Memory Footprint (TP3 on 3× 80 GB)

| Component | Per-Card VRAM |
|---|---:|
| Model weights (7 MXFP4 + 33 A4NX + FP8 dense + MXFP4 MTP) | `71.53 GiB` |
| Vision tower + aligner (`VLLM_DSV41_OFFLOAD_VISION_EMBED=1`) | `0 B` (`0.904 GiB` pinned host RAM) |
| CUDA graphs (`[1,2,3,4,5,6,8,12,16,18,20,24]`) | `0.98 GiB` |
| Available KV cache (`gpu_memory_utilization=0.97`) | `2.56 GiB` (**`1,344,302` tokens** = `2.56×` at `524,288` context) |
