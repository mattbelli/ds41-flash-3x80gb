# Benchmarks & Quality Verification

All measurements below were collected on one host:
- **CPU / RAM:** AMD EPYC 7V12 (64 cores, 1 NUMA node), 128 GB DDR4-3200
- **GPUs:** 3× NVIDIA GA100 flashed/unlocked to A100 80GB PCIe (`10de:20b5`, `81,920 MiB`, VBIOS `92.00.A0.00.03`; `sm_80`; `126 / 122 / 110 SMs`, `300 W` power limit, `1605 MHz` max core / `1512 MHz` mem; PCIe **P2P enabled**)
  - **Current host:** Tyan `S8030GM2NE`, PCIe **Gen4** x16/x16/x4 (the x4 card is serial `1322921014934`, missing its 0201 lane capacitors)
  - **Tables below (v3/v2/v1) were measured on the earlier board:** Supermicro `H11SSL-i`, PCIe **Gen3** x16/x16/x4 — the Gen3 → Gen4 delta is the *PCIe Gen3 → Gen4* subsection under §2;
- **Storage:** NVMe SSD holding both the hybrid checkpoint (`209.2 GiB` for `hyb6mx-14t3`) and DeepSeek's Engram tables (`189 GiB`)

## 1. Quality (KL Divergence vs Official DeepSeek-V4.1-Flash API)

Measured via teacher-forced top-100 logprobs (`vllm_agree.py --path prompt --k 100`) on 40 non-overlapping texts (`13,753` positions: 16 code, 12 prose, 12 technical) against official API reference logits (original NLL = `0.1780`; API self-noise ≈ `0.012–0.019`):

### Full 6-Round All-40 `t3` Shootout & Historical Progression

| Stack / Checkpoint | Routed Experts (`MXFP4 / t3 / 2.5d3`) | Overall KL | Code KL | Prose KL | Tech KL | Top-1 (`Prose`) | NLL | Misses | GPU KV (`@ 524K`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| 🏆 **v3: `hyb6mx-14t3` (Default)** | **`6 / 14 / 20` FITQ `SyAv`** | **`0.0307`** | `0.0054` | **`0.0777`** | **`0.0145`** | **`96.8%` (`93.7%`)** | `0.2080` | **`57`** | `1.99 GiB` (`1,049,935` tok, `2.00×`) |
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

**v3 `hyb6mx-14t3` vs v2 `r1-fitq33`:**
- **All 40 texts:** `ΔKL = −0.001785` (**`−5.5%`**, `95% CI [−0.002824, −0.000928]`, statistically significant)
- **Code (16 texts):** `ΔKL = −0.000777` (**`−12.6%`**, `95% CI [−0.001046, −0.000535]`, statistically significant; top-1 `99.1%`)
- **Prose (12 texts):** `ΔKL = −0.003913` (**`−4.8%`**, `95% CI [−0.006567, −0.001557]`, statistically significant; top-1 `93.3% → 93.7%`, misses `13 → 9`)
- **Tech (12 texts):** `ΔKL = −0.000881` (**`−5.7%`**, `95% CI [−0.001868, −0.000209]`, statistically significant; top-1 `96.8% → 97.0%`)
- **Run-to-run repeatability (A vs B):** **`+0.000000`** (`95% CI [+0.000000, +0.000000]` across all 40 texts & all 3 domains)

**v3 `hyb6mx-14t3` vs v1 `r1-all-tc` (A4NX):**
- **All 40 texts:** `ΔKL = −0.007045` (**`−18.7%`**, `95% CI [−0.010979, −0.003722]`, statistically significant)
- **Code / Prose / Tech:** `−0.002092` (`−27.9%`) / `−0.015896` (`−17.0%`) / `−0.004206` (`−22.5%`) — all statistically significant!

**Why `hyb6mx-14t3` won the shootout:**
- Dropping `L09` from MXFP4 (`hyb6mx-10t3`) degraded prose KL by `+0.0014` despite a modest local layer-proxy score, because `L09` acts as an early-layer prose anchor amplified through 30 downstream residual layers.
- Dropping `L35` from MXFP4 (`hyb6mx-dropL35`) had zero prose cost (`−0.00003` KL) while freeing `1.96 GiB` to upgrade `L30, L31, L32` and gain `+76,791` KV tokens.
- Adding the next four highest-gain layers (`L21, L23, L33, L34`) into `t3` (`hyb6mx-14t3`) cut prose KL by a full `−0.0039` (`0.0816 → 0.0777`), cut code (`0.0062 → 0.0054`) and tech (`0.0154 → 0.0145`), raised HumanEval to `159/164`, and landed cleanly on **`2.00×` concurrency at 524K (`1,049,935` KV tokens)**.

### Task Benchmark (HumanEval)

- **v3 `hyb6mx-14t3` HumanEval** (164 problems, greedy, thinking off): **`159 / 164` (`96.95%`)** in `207 s` (`82,060` completion tokens, **`396.4 tok/s`** aggregate; failed: `32, 127, 129, 132, 145`).
- v2 `r1-fitq33`: `158 / 164` (`96.34%`) in `210 s` (`81,352` tokens, `387.4 tok/s`).
- v1 `r1-all-tc`: `158 / 164` (`96.34%`) in `208.5 s` (`383.7 tok/s`).

## 2. Throughput (Speed)

### MIA Decode Protocol (`temperature=0`, thinking off)

| Stack | Concurrency | Structured | Code | Prose | Notes |
|---|---|---:|---:|---:|---|
| **v3 `hyb6mx-14t3`** | **1 user** (median of 5) | **`374.7 tok/s`** (`4.97/5` acc) | **`280.0 tok/s`** (`3.52/5` acc) | **`183.9 tok/s`** (`1.91/5` acc) | `15.89–16.32 ms` per verify step |
| **v3 `hyb6mx-14t3`** | **4 users** (agg / per-user) | **`673.8`** (`190.1/u`) | **`296.6`** (`142.7/u`) | **`371.1`** (`101.8/u`) | `DSV41_DYNK=accept:3,5`; code finished in `239` vs `333` tok (per-user faster!) |
| v2 `r1-fitq33` | 1 user (median of 5) | `375.0 tok/s` (`4.97/5` acc) | `278.2 tok/s` (`3.52/5` acc) | `185.3 tok/s` (`2.01/5` acc) | `15.88–16.21 ms` per verify step |
| v2 `r1-fitq33` | 4 users (agg / per-user) | `646.6` (`183.8/u`) | `347.3` (`140.6/u`) | `361.5` (`99.5/u`) | `DSV41_DYNK=accept:3,5` |
| v1 `r1-all-tc` | 1 user (median of 5) | `375.3 tok/s` (`4.97/5` acc) | `283.6 tok/s` (`3.75/5` acc) | `188.6 tok/s` (`2.12/5` acc) | `15.9–16.2 ms` per verify step |
| v1 `r1-all-tc` | 4 users (agg / per-user) | `644.6` (`183.5/u`) | `387.4` (`138.8/u`) | `380.1` (`103.9/u`) | `DSV41_DYNK=accept:3,5` |

### Labbench 1-User Decode (400 completion tokens, median of 3)

| Workload | **v3 `hyb6mx-14t3`** | v2 `r1-fitq33` | v1 `r1-all-tc` |
|---|---:|---:|---:|
| Structured | **`374.4`** (`375.0 / 374.4 / 374.2`) | `373.7` | `376.3` |
| Code | **`332.2`** (`320.2 / 341.8 / 332.2`) | `341.7` | `352.9` |
| Prose | **`189.7`** (`189.2 / 189.7 / 194.6`) | `180.0` | `190.7` |

### PCIe Gen3 → Gen4 (`Tyan S8030GM2NE`)

Same cards, image, preset and tuning; only the motherboard changed (Supermicro `H11SSL-i` Gen3 x16/x16/x4 → Tyan `S8030GM2NE` Gen4 x16/x16/x4). Measured on the successor `vllm-ampere-next:prod-20261209` stack with the same TP3 `hyb6mx-14t3` checkpoint, so treat the deltas as the link effect rather than absolute scores for this repo's image. `0` NVRM Xids; `p2p r/w` `OK` on all pairs; ECC enabled, `0` uncorrectable.

| Benchmark | Gen3 `H11SSL-i` | Gen4 `S8030GM2NE` | Gain |
|---|---:|---:|---:|
| 1-user structured (labbench) | `369.6 tok/s` | **`398.9 tok/s`** (peak `399.5`) | **`+7.9%`** |
| 1-user code (labbench) | `354.5 tok/s` | **`370.5 tok/s`** | **`+4.5%`** |
| 1-user prose (labbench) | `192.0 tok/s` | **`194.8 tok/s`** | **`+1.5%`** |
| 1-user step latency (mia) | `15.80–16.64 ms` | **`14.68–15.23 ms`** | **`7–8.5%` faster/step** |
| 4-user structured (per-user / agg) | `204.9` / `691.7 tok/s` | **`246.3` / `794.4 tok/s`** | **`+20.2%` /u · `+14.8%` agg** |
| 4-user code (per-user / agg) | `158.9` / `288.8 tok/s` | **`190.3` / `302.9 tok/s`** | **`+19.8%` /u · `+4.9%` agg** |
| 4-user prose (per-user / agg) | `97.5` / `354.0 tok/s` | **`124.6` / `431.6 tok/s`** | **`+27.8%` /u · `+21.9%` agg** |
| 4-user step latency (mia) | `7.02–7.69 ms` | **`6.04–6.32 ms`** | **`12–17.8%` faster/step** |
| 50K cold prefill (median of 3) | `3,325 tok/s` (`15.05 s`) | **`4,318 tok/s`** (`11.53–11.59 s`; runs `3,459` / `4,340` / `4,318`) | **`+29.9%` (`-3.5 s`)** |

Gen3 baselines: labbench and 4-user MIA from the Gen3 `live-cutover` run (`gmu968`); 1-user MIA step latency and 50K prefill from Gen3 Phase 3E Clean (`16.09 / 16.64 / 15.80 ms`, `3,325 tok/s` from runs `2,757 / 3,325 / 3,328`). 1-user MIA is quoted as **step latency** rather than `tok/s` because greedy acceptance shifted with the new GPU rank order (`0.76 → 0.63` code, `0.44 → 0.37` prose) even though every step got faster.

The `~28–30%` of 50K prefill still spent waiting on the Gen4 **x4** card's `~6.3 GB/s` link is the headroom the `0201` cap mod removes (projected `~5,400–5,900 tok/s`). Raw receipts: [`results/s8030-gen4-20261211/`](https://github.com/mattbelli/cmp-llm-lab/tree/main/results/s8030-gen4-20261211); analysis: [`S8030_GEN4_RESULTS.md`](https://github.com/mattbelli/cmp-llm-lab/blob/main/vllm-ampere-next/S8030_GEN4_RESULTS.md).

### Prefill, Mixed Workload & Multimodal

- **50K cold prefill** (War and Peace, `50,026` tokens, `cached=0`, 3 runs):
  - **v3 `hyb6mx-14t3`:** **`1,799 tok/s` median** (`1776`, `1799`, `1799 tok/s`; `27.81 s`). *(v2 `r1-fitq33`: `1,892 tok/s` / `26.4 s`; v1 `r1-all-tc`: `2,000 tok/s` / `25.0 s`.)*
- **Mixed 1 generator + 50K cold reader** (`mixtest 50000 9000`):
  - **v3 `hyb6mx-14t3`:** Generator `130 tok/s` alone → **`76.0 tok/s`** during the 50K read (`9000/9000` tokens, `0` errors, tight pauses `[0.28, 0.29, 0.29] s`); Reader **`508 tok/s`** (`98.57 s`). *(v2 `r1-fitq33`: `114.6 tok/s` decode + `666 tok/s` read; v1 `r1-all-tc`: `110.7 tok/s` decode + `658 tok/s` read.)*
- **Multimodal image check:** `256×256` PNG uploaded to host-offloaded BF16 vision tower and answered accurately in **`0.37 s`** (v2: `0.37 s`, v1: `0.42 s`), plus `smoke.py` chat + tool call + `64×64` PNG `3/3 PASS`.
- **Stability:** **`0` `NVRM: Xid`** kernel errors across all 6 shootout runs and full live benchmark suites.

## 3. Memory Footprint (TP3 on 3× 80 GB)

| Component | **v3 `hyb6mx-14t3`** | `hyb6mx-dropL35` | v2 `r1-fitq33` | `all40-t3` |
|---|---:|---:|---:|---:|
| Model weights / card | `72.11 GiB` | `71.41 GiB` | `71.53 GiB` | `71.75 GiB` |
| Vision tower + aligner (pinned host RAM) | `0 B` (`0.904 GiB` host) | `0 B` | `0 B` | `0 B` |
| CUDA graphs (`[1,2,3,4,5,6,8,12,16,18,20,24]`) | `0.98 GiB` | `0.98 GiB` | `0.98 GiB` | `0.98 GiB` |
| Available KV cache (`gpu_memory_utilization=0.97`) | **`1.99 GiB` (`1,049,935` tok, `2.00×`)** | **`2.69 GiB` (`1,421,093` tok, `2.71×`)** | `2.56 GiB` (`1,344,302` tok, `2.56×`) | `2.33 GiB` (`1,231,266` tok, `2.35×`) |
