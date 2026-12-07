# Benchmarks & Quality Verification

All measurements below were collected on one host:
- **CPU / RAM:** AMD EPYC 7V12 (64 cores, 1 NUMA node), 128 GB DDR4-3200
- **GPUs:** 3× NVIDIA CMP 170HX unlocked/flashed to 80 GB (`sm_80`; `126 / 122 / 110 SMs`, `300 W` power limit, `1605 MHz` max core / `1512 MHz` mem; 2× PCIe Gen3 x16 + 1× Gen3 x4, P2P enabled)
- **Storage:** NVMe SSD holding both the hybrid checkpoint (`207.45 GiB`) and DeepSeek's Engram tables (`189 GiB`)

## 1. Quality (KL Divergence vs Official DeepSeek-V4.1-Flash API)

Measured via teacher-forced top-100 logprobs (`vllm_agree.py --path prompt --k 100`) on 40 non-overlapping texts (`13,753` positions: 16 code, 12 prose, 12 technical) against official API reference logits (original NLL = `0.1780`; API self-noise ≈ `0.012–0.019`):

| Stack / Checkpoint | Routed Experts (40 Trunk Layers) | Overall KL | Code KL | Prose KL | Tech KL | Top-1 | NLL | Repeat Diff |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **v2: `r1-fitq33` (FITQ 1.0 `SyAv`, TP3)** | **7 MXFP4 + 6 FITQ `t3` + 27 FITQ `t2p5dt3`** | **`0.0325`** | **`0.0062`** | **`0.0816`** | **`0.0154`** | **`96.6%`** | **`0.2081`** | **`0.000000`** |
| Wave 2: `r1-fitq14` (TP3) | 7 MXFP4 + 6 FITQ `t3` + 8 FITQ `t2p5dt3` + 19 A4NX | `0.0348` | `0.0069` | `0.0862` | `0.0174` | `96.4%` | `0.2140` | `0.000000` |
| Pilot 1: `r1-fitq6` (TP3) | 7 MXFP4 + 6 FITQ `t3` + 27 A4NX `2.5d3.0` | `0.0358` | `0.0071` | `0.0893` | `0.0172` | `96.3%` | `0.2148` | `0.000000` |
| v1: `r1-all-tc` (A4NX, TP3) | 7 MXFP4 + 6 A4NX `3.0` + 27 A4NX `2.5d3.0` | `0.0378` | `0.0075` | `0.0936` | `0.0187` | `96.3%` | `0.2148` | `0.000000` |
| Previous P1 (`tp3-opt2`) | 2 MXFP4 (`25,26`) + 38 EXL3 `mul1` (`2–3b`) | `0.0420` | `0.0077` | `0.1053` | `0.0206` | `96.1%` | — | `0.000000` |
| Stock hybrid (no MXFP4) | 40 EXL3 `mul1` (`2–3b`, LibertAI 2.9bpw) | `0.0453` | — | — | — | `95.8%` | — | `0.000000` |
| AlexBrandes `2.2bpw` (PP3 on our 3 cards) | 11 A4NX `2.5` + 29 A4NX `2.0` (INT8 dense) | `0.1098` | `0.0154` | `0.2799` | `0.0541` | `93.6%` | — | `0.000000` |

### Paired Bootstrap Comparisons (40 Texts)

**v2 `r1-fitq33` vs v1 `r1-all-tc` (full 33-layer FITQ swap at +0.000 MiB VRAM):**
- **All 40 texts:** `ΔKL = −0.005260` (**`−13.9%`**, `95% CI [−0.009067, −0.001998]`, statistically significant)
- **Code (16 texts):** `ΔKL = −0.001315` (**`−17.5%`**, `95% CI [−0.002277, −0.000370]`, statistically significant; top-1 `98.9% → 99.1%`)
- **Prose (12 texts):** `ΔKL = −0.011983` (**`−12.8%`**, `95% CI [−0.022187, −0.002252]`, statistically significant; top-1 `92.9% → 93.3%`, NLL `0.2997 → 0.2831`)
- **Tech (12 texts):** `ΔKL = −0.003324` (**`−17.8%`**, `95% CI [−0.005090, −0.001929]`, statistically significant; top-1 `96.5% → 96.8%`)

**Incremental breakdown across FITQ waves (zero diminishing returns on `2.5d3.0`):**
- Pilot 1 (`6 × t3` on `L22, 27, 36–39` vs `r1-all-tc`): `ΔKL = −0.001933` (`−0.000322`/layer, 95% CI `[−0.003565, −0.000489]`, sig)
- Wave 2 (`8 × t2p5dt3` on `L20–21, 23, 30–34` vs `r1-fitq6`): `ΔKL = −0.000998` (`−0.000125`/layer)
- Wave 3 (`19 × t2p5dt3` on `L0–8, L10–19` vs `r1-fitq14`): `ΔKL = −0.002329` (`−0.000123`/layer; `tech` alone `−0.002010`, CI `[−0.003697, −0.000448]`)
- All 27 `2.5d3.0` layers combined (`r1-fitq33` vs `r1-fitq6`): `ΔKL = −0.003327` (`95% CI [−0.007173, −0.000066]`, statistically significant on its own!)

### Task Benchmark (HumanEval)

- **v2 `r1-fitq33` HumanEval** (164 problems, greedy, thinking off): **`158 / 164` (`96.34%`)** in `210 s` (`81,352` completion tokens, **`387.4 tok/s`** aggregate; v1 `r1-all-tc`: `158 / 164` in `208.5 s`, `383.7 tok/s`).

## 2. Throughput (Speed)

### MIA Decode Protocol (`temperature=0`, thinking off)

| Stack | Concurrency | Structured | Code | Prose | Notes |
|---|---|---:|---:|---:|---|
| **v2 `r1-fitq33`** | **1 user** (median of 5) | **`375.0 tok/s`** (`4.97/5` acc) | **`278.2 tok/s`** (`3.52/5` acc) | **`185.3 tok/s`** (`2.01/5` acc) | `15.88–16.21 ms` per verify step |
| **v2 `r1-fitq33`** | **4 users** (aggregate, median of 3) | **`646.6 tok/s`** (`183.8/u`) | **`347.3 tok/s`** (`140.6/u`) | **`361.5 tok/s`** (`99.5/u`) | `DSV41_DYNK=accept:3,5`; code finished in `333` vs `380` tok |
| v1 `r1-all-tc` | 1 user (median of 5) | `375.3 tok/s` (`4.97/5` acc) | `283.6 tok/s` (`3.75/5` acc) | `188.6 tok/s` (`2.12/5` acc) | `15.9–16.2 ms` per verify step |
| v1 `r1-all-tc` | 4 users (aggregate, median of 3) | `644.6 tok/s` (`183.5/u`) | `387.4 tok/s` (`138.8/u`) | `380.1 tok/s` (`103.9/u`) | `DSV41_DYNK=accept:3,5` |

### Labbench 1-User Decode (400 completion tokens, median of 3)

| Workload | v2 `r1-fitq33` Decode tok/s | v1 `r1-all-tc` Decode tok/s |
|---|---:|---:|
| Structured | **`373.7`** (`352.8 / 373.7 / 374.7`) | `376.3` |
| Code | **`341.7`** (`341.7 / 352.1 / 321.9`) | `352.9` |
| Prose | **`180.0`** (`181.8 / 180.0 / 176.3`) | `190.7` |

### Prefill, Mixed Workload & Multimodal

- **50K cold prefill** (War and Peace, `50,025` tokens, `cached=0`, 3 runs):
  - **v2 `r1-fitq33`:** **`1,892 tok/s` median** (`1875`, `1893`, `1892 tok/s`; `26.4 s`, `-5.4%` vs v1 A4NX `2,000 tok/s` / `25.0 s`).
- **Mixed 1 generator + 50K cold reader** (`mixtest 50000 9000`):
  - **v2 `r1-fitq33`:** Generator `125 tok/s` alone → **`114.6 tok/s`** during the 50K read (`9000/9000` tokens, `0` errors, pauses `[0.29, 0.29, 0.49] s`); Reader **`666 tok/s`** (`75.15 s`). *(v1 `r1-all-tc`: `110.7 tok/s` decode + `658 tok/s` read.)*
- **Multimodal image check:** `256×256` PNG uploaded to host-offloaded BF16 vision tower and answered accurately in **`0.37 s`** (v1: `0.42 s`), plus `smoke.py` chat + tool call + `64×64` PNG `3/3 PASS`.
- **Stability:** **`0` `NVRM: Xid`** kernel errors across all qualification and live benchmark runs.

## 3. Memory Footprint (TP3 on 3× 80 GB — Identical Between v1 and v2)

| Component | Per-Card VRAM |
|---|---:|
| Model weights (7 MXFP4 + 33 FITQ `SyAv` + FP8 dense + MXFP4 MTP) | `71.53 GiB` (`+0.000 MiB` vs A4NX) |
| Vision tower + aligner (`VLLM_DSV41_OFFLOAD_VISION_EMBED=1`) | `0 B` (`0.904 GiB` pinned host RAM) |
| CUDA graphs (`[1,2,3,4,5,6,8,12,16,18,20,24]`) | `0.98 GiB` |
| Available KV cache (`gpu_memory_utilization=0.97`) | `2.56 GiB` (**`1,344,302` tokens** = `2.56×` at `524,288` context) |
