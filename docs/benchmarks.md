# Benchmarks & Quality Verification

All measurements below were collected on one host:
- **CPU / RAM:** AMD EPYC 7V12 (64 cores, 1 NUMA node), 128 GB DDR4-3200
- **GPUs:** 3× NVIDIA GA100 flashed/unlocked to A100 80GB PCIe (`10de:20b5`, `81,920 MiB`, VBIOS `92.00.A0.00.03`; `sm_80`; `126 / 122 / 110 SMs`, `300 W` power limit, `1605 MHz` max core / `1512 MHz` mem; PCIe **P2P enabled**)
  - **Current host (v4):** Tyan `S8030GM2NE`, PCIe **Gen4** x16/x16/x4 (the x4 card is serial `1322921014934`, missing its 0201 lane capacitors)
  - **Earlier host (v1–v3 & Gen3 baseline):** Supermicro `H11SSL-i`, PCIe **Gen3** x16/x16/x4
- **Storage:** NVMe SSD holding both the hybrid checkpoint (`209.2 GiB` for `hyb6mx-14t3`) and DeepSeek's Engram tables (`189 GiB`)

## 1. v4 V2 Engine Throughput (Current Default Stack, `hyb6mx-14t3`)

Measured on the v4 V2 engine (`prod-20261212` parity: `vllm 0.35.0` V2 + `vllm-sm80` + FITQ `cb=5` + 6 MXFP4 + `fp8_gemv` dense + cut-through `ring3`/`CeRing(3)` + fixed `cap_drafts` + Gen4-calibrated DSpark adaptive depth + `KV_OFFLOAD_GB=32`) on Gen4 `S8030GM2NE` (`0` volatile ECC errors, `0` NVRM Xids):

### Decode Benchmarks (`temperature=0`, thinking off, `hyb6mx-14t3`)

| Benchmark | Structured | Code | Prose | Notes |
|---|---:|---:|---:|---|
| **v4 Labbench 1-user** (`400` tok, median of 3) | **`399.1 tok/s`** (`399.0/399.3/399.1`) | **`370.1 tok/s`** (`344.2/370.2/370.1`) | **`205.2 tok/s`** (`205.1/205.2/205.2`) | `+10.4 tok/s` prose vs pre-fix `prod-20261209` (`194.8`) |
| **v4 MIA 1-user** | **`395.2 tok/s`** (`15.07 ms`, `0.994` acc) | **`267.1 tok/s`** (`15.34 ms`, `0.6258` acc) | **`204.0 tok/s`** (`15.16 ms`, `0.4202` acc) | Beats both broken (`194.2`) & Gen3-curve (`199.5`) prose |
| **v4 MIA 4-user** (per-user / agg) | **`246.4 /u` · `808.8` agg** (`6.04 ms`) | **`192.1 /u` · `318.5` agg** (`6.12 ms`) | **`114.6 /u` · `411.7` agg** (`6.48 ms`) | Gen4-calibrated `b=2..4` `tau` trimming |
| *Legacy v3 (V1, Gen3)* Labbench 1-user | `374.4 tok/s` | `332.2 tok/s` | `189.7 tok/s` | Reference legacy V1 stack on Gen3 |
| *Legacy v3 (V1, Gen3)* MIA 1-user | `374.7 tok/s` | `280.0 tok/s` | `183.9 tok/s` | `15.89–16.32 ms/step` |
| *Legacy v3 (V1, Gen3)* MIA 4-user | `190.1 /u` · `673.8` agg | `142.7 /u` · `296.6` agg | `101.8 /u` · `371.1` agg | `DSV41_DYNK=accept:3,5` |

### Sampled Generation (`temperature=1.0`, Gen4-Calibrated Adaptive Depth)

| Workload (`temp=1.0`, `max_tokens=512–1024`) | Old Gen3 Policy | **v4 Gen4-Calibrated Policy** | Gain | Anomalies (`>14,000` tok) |
|---|---:|---:|---:|---:|
| `sampled_prose_max` | `106.0 tok/s` | **`121.9 tok/s`** | **`+15.0%`** | **`0`** |
| `sampled_agent_max` | `154.4 tok/s` | **`170.3 tok/s`** | **`+10.3%`** | **`0`** |

- **Smoke & multimodal verification (`tools/smoke.py`):** chat (`'OK'`), tool call (`get_weather({"city": "Tokyo"})`), and `64×64` PNG image (host-offloaded BF16 vision tower) **`3/3 PASS`**.
- **CPU regression gate:** **`192 / 192`** unit, FITQ bit-exact math, `cap_drafts`/`RejectionSampler` `TRITON_INTERPRET=1` parity, and `vllm-sm80` seam tests passing inside the standalone image.

### PCIe Gen3 → Gen4 Link-Upgrade Isolation (`Tyan S8030GM2NE` vs `Supermicro H11SSL-i`)

Identical V2 engine (`prod-20261209`), weights (`hyb6mx-14t3`), and tuning; only the motherboard changed (Gen3 x16/x16/x4 → Gen4 x16/x16/x4). `0` NVRM Xids; `p2p r/w` `OK` on all pairs; ECC enabled, `0` uncorrectable.

| Benchmark | Gen3 `H11SSL-i` | Gen4 `S8030GM2NE` | Gain |
|---|---:|---:|---:|
| 1-user structured (labbench) | `369.6 tok/s` | **`398.9 tok/s`** (peak `399.5`) | **`+7.9%`** |
| 1-user code (labbench) | `354.5 tok/s` | **`370.5 tok/s`** | **`+4.5%`** |
| 1-user prose (labbench) | `192.0 tok/s` | **`194.8 tok/s`** *(v4 `prod-20261212`: **`205.2`**)* | **`+1.5%`** |
| 1-user step latency (mia) | `15.80–16.64 ms` | **`14.68–15.23 ms`** | **`7–8.5%` faster/step** |
| 4-user structured (per-user / agg) | `204.9` / `691.7 tok/s` | **`246.3` / `794.4 tok/s`** *(v4: **`246.4` / `808.8`**)* | **`+20.2%` /u · `+14.8%` agg** |
| 4-user code (per-user / agg) | `158.9` / `288.8 tok/s` | **`190.3` / `302.9 tok/s`** *(v4: **`192.1` / `318.5`**)* | **`+19.8%` /u · `+4.9%` agg** |
| 4-user prose (per-user / agg) | `97.5` / `354.0 tok/s` | **`124.6` / `431.6 tok/s`** *(v4: **`114.6` / `411.7`**)* | **`+27.8%` /u · `+21.9%` agg** |
| 4-user step latency (mia) | `7.02–7.69 ms` | **`6.04–6.32 ms`** | **`12–17.8%` faster/step** |
| **50K cold prefill** (median of 3) | `3,325 tok/s` (`15.05 s`) | **`4,318 tok/s`** (`11.53–11.59 s`; runs `3,459` / `4,340` / `4,318`) | **`+29.9%` (`-3.5 s`)** |

Gen3 baselines: labbench and 4-user MIA from the Gen3 `live-cutover` run (`gmu968`); 1-user MIA step latency and 50K prefill from Gen3 Phase 3E Clean (`16.09 / 16.64 / 15.80 ms`, `3,325 tok/s` from runs `2,757 / 3,325 / 3,328`). The `~28–30%` of 50K prefill still spent waiting on the Gen4 **x4** card's `~6.3 GB/s` link is the headroom the `0201` cap mod removes (projected `~5,400–5,900 tok/s`). Raw receipts: [`results/s8030-gen4-20261211/`](https://github.com/mattbelli/cmp-llm-lab/tree/main/results/s8030-gen4-20261211); analysis: [`S8030_GEN4_RESULTS.md`](https://github.com/mattbelli/cmp-llm-lab/blob/main/vllm-ampere-next/S8030_GEN4_RESULTS.md).

## 2. Quality (KL Divergence vs Official DeepSeek-V4.1-Flash API)

Measured via teacher-forced top-100 logprobs (`vllm_agree.py --path prompt --k 100`) on 40 non-overlapping texts (`13,753` positions: 16 code, 12 prose, 12 technical) against official API reference logits (original NLL = `0.1780`; API self-noise ≈ `0.012–0.019`). Checkpoint quality & HumanEval below were measured on the v3 Gen3 engine (identical weights; not re-measured on Gen4).

### Full 6-Round All-40 `t3` Shootout & Historical Progression

| Stack / Checkpoint | Routed Experts (`MXFP4 / t3 / 2.5d3`) | Overall KL | Code KL | Prose KL | Tech KL | Top-1 (`Prose`) | NLL | Misses | Legacy v3 FP8 KV (`@ 524K`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| 🏆 **`hyb6mx-14t3` (Default)** | **`6 / 14 / 20` FITQ `SyAv`** | **`0.0307`** | `0.0054` | **`0.0777`** | **`0.0145`** | **`96.8%` (`93.7%`)** | `0.2080` | **`57`** | `1.99 GiB` (`1,049,935` tok, `2.00×`) |
| `hyb6mx-dropL35` *(max KV preset)* | `6 / 10 / 24` FITQ `SyAv` | `0.0324` | `0.0059` | `0.0816` | `0.0153` | `96.7%` (`93.7%`) | **`0.2077`** | `60` | **`2.69 GiB` (`1,421,093` tok, `2.71×`)** |
| v2: `r1-fitq33` | `7 / 6 / 27` FITQ `SyAv` | `0.0325` | `0.0062` | `0.0816` | `0.0154` | `96.6%` (`93.3%`) | `0.2081` | `67` | `2.56 GiB` (`1,344,302` tok, `2.56×`) |
| `hyb5mx-15t3` | `5 / 15 / 20` FITQ `SyAv` | `0.0325` | `0.0055` | `0.0825` | `0.0154` | `96.4%` (`93.2%`) | `0.2098` | `61` | `2.64 GiB` (`1,395,383` tok, `2.66×`) |
| `hyb6mx-10t3` *(dropped L09)* | `6 / 10 / 24` FITQ `SyAv` | `0.0327` | `0.0058` | `0.0830` | `0.0153` | `96.6%` (`93.3%`) | `0.2092` | `61` | `2.68 GiB` (`1,409,200` tok, `2.69×`) |
| `hyb4mx-20t3` | `4 / 20 / 16` FITQ `SyAv` | `0.0328` | **`0.0051`** | `0.0845` | `0.0149` | `96.5%` (`93.0%`) | `0.2100` | `61` | `2.57 GiB` (`1,352,570` tok, `2.58×`) |
| `r1-fitq14` *(v2 wave 2)* | `7 MXFP4 + 14 FITQ + 19 A4NX` | `0.0348` | `0.0069` | `0.0862` | `0.0174` | `96.4%` | `0.2140` | — | `2.56 GiB` (`1,344,302` tok, `2.56×`) |
| `r1-fitq6` *(v2 pilot 1)* | `7 MXFP4 + 6 FITQ + 27 A4NX` | `0.0358` | `0.0071` | `0.0893` | `0.0172` | `96.3%` | `0.2148` | — | `2.56 GiB` (`1,344,302` tok, `2.56×`) |
| `all40-t3` *(pure 3.0 bpw)* | `0 / 40 / 0` FITQ `SyAv` | `0.0359` | **`0.0051`** | `0.0935` | `0.0158` | `96.4%` (`92.9%`) | `0.2143` | `66` | `2.33 GiB` (`1,231,266` tok, `2.35×`) |
| v1: `r1-all-tc` (A4NX) | `7 / 6 / 27` A4NX | `0.0378` | `0.0075` | `0.0936` | `0.0187` | `96.3%` (`92.9%`) | `0.2148` | `69` | `2.56 GiB` (`1,344,302` tok, `2.56×`) |
| Previous P1 (`tp3-opt2`) | `2 MXFP4 + 38 EXL3 mul1 (2–3b)` | `0.0420` | `0.0077` | `0.1053` | `0.0206` | `96.1%` | — | — | — |
| Stock hybrid (no MXFP4) | `40 EXL3 mul1 (LibertAI 2.9bpw)` | `0.0453` | — | — | — | `95.8%` | — | — | — |
| AlexBrandes `2.2bpw` (PP3) | `11 A4NX 2.5 + 29 A4NX 2.0` | `0.1098` | `0.0154` | `0.2799` | `0.0541` | `93.6%` | — | — | — |

### Paired Bootstrap Comparisons (40 Texts)

- **`hyb6mx-14t3` vs `r1-fitq33`:** All 40 texts `ΔKL = −0.001785` (**`−5.5%`**, `95% CI [−0.002824, −0.000928]`); Code `−12.6%`, Prose `−4.8%` (`−0.003913`), Tech `−5.7%` — all statistically significant. Run-to-run repeatability (A vs B): **`+0.000000`**.
- **`hyb6mx-14t3` vs v1 `r1-all-tc` (A4NX):** All 40 texts `ΔKL = −0.007045` (**`−18.7%`**, `95% CI [−0.010979, −0.003722]`); Code `−27.9%`, Prose `−17.0%`, Tech `−22.5%` — all statistically significant.
- **HumanEval** (164 problems, greedy, thinking off, measured on v3 Gen3): **`hyb6mx-14t3`: `159 / 164` (`96.95%`)** (`r1-fitq33` & `r1-all-tc`: `158 / 164`, `96.34%`).

## 3. Memory Footprint (TP3 on 3× 80 GB)

### v4 V2 Engine (`--kv-cache-dtype auto` BF16 KV, `gpu_memory_utilization=0.968`)

| Component | **`hyb6mx-14t3` (v4 Default)** | Notes |
|---|---:|---|
| Model weights / card | **`72.0 GiB`** | 6 MXFP4 + 34 FITQ `cb=5` + 210 dense `fp8_gemv` (`1.004 B/param`) + MXFP4 DSpark |
| Vision tower + aligner (pinned host RAM) | **`0 B`** (`0.904 GiB` host) | Uploaded on demand for image requests |
| GPU KV cache (BF16 compressed MLA) | **`2.09 GiB` (`631,026` tok, `1.20×` @ 524K)** | Higher-precision BF16 KV vs legacy FP8 KV |
| Optional CPU RAM KV offload (`KV_OFFLOAD_GB=32`) | **~10M tokens** (`32 GiB` host RAM) | Native V2 `OffloadingConnector` prefix cache tier |

### Historical v1–v3 Memory Footprint (Legacy V1, `--kv-cache-dtype fp8_ds_mla`, `gpu_memory_utilization=0.97`)

| Component | `hyb6mx-14t3` | `hyb6mx-dropL35` | `r1-fitq33` | `all40-t3` |
|---|---:|---:|---:|---:|
| Model weights / card | `72.11 GiB` | `71.41 GiB` | `71.53 GiB` | `71.75 GiB` |
| Available FP8 GPU KV (`@ 524K`) | `1.99 GiB` (`1,049,935` tok, `2.00×`) | `2.69 GiB` (`1,421,093` tok, `2.71×`) | `2.56 GiB` (`1,344,302` tok, `2.56×`) | `2.33 GiB` (`1,231,266` tok, `2.35×`) |

*(Legacy v3 Gen3 mixed workload & prefill reference: 50K cold prefill `1,799 tok/s` vs **v4 Gen4 `4,318 tok/s`** (`2.40×`); mixed 1 generator + 50K reader `76.0 tok/s` decode + `508 tok/s` read with `0` errors.)*
