# Notices and Licences

This repository's own scripts, configuration files, documentation, and original glue code are
MIT-licensed (see [LICENSE](LICENSE)). Derived and adapted engine components in [`csrc_ext/`](csrc_ext/),
[`overlay/`](overlay/), and [`encode/fitq/`](encode/fitq/) carry **Apache-2.0** (and **MIT** for ExLlamaV3 /
DeepGEMM / GNmac-lab / FLA derived portions) as detailed below.

> **Licence note:** Since v4 (and preserved in v5), all code built into the Docker image
> (`kprinssu/vllm-170hx`, Morrowmake `vllm-sm80`, `csrc_ext/`, `overlay/`) is permissively
> licensed under **Apache-2.0** and **MIT** (zero `AGPL-3.0-only` dependencies).

## Components in this repository

- **Apache-2.0:**
  - [`csrc_ext/fitq/`](csrc_ext/fitq/) (`csrc/`, `build_fitq.py`, `test_fitq_math_cpu.py`, `LICENSE`, `NOTICE.upstream`):
    Standalone FITQ 1.0 (`t2..t6`, `rot_in 128..1024`, ABI v2) `sm_80` INT8 Tensor Core routed-expert
    CUDA extension implementing the `Morrowmake/fitq` 1.0 specification. Retains the Apache-2.0
    `sm_80` IMMA MoE kernel template lineage from `AlexBrandes/vllm` (`0342f80c51`, see
    `csrc_ext/fitq/NOTICE.upstream`); the legacy A4NX runtime, codebook 4, and extension were
    removed in v5.
  - [`csrc_ext/mxfix/`](csrc_ext/mxfix/): Marlin MoE WNA16 kernel sources from upstream vLLM
    (`c62590e0`) with a `-DMXFIX_DP` data-parallel determinism guard.
  - [`csrc_ext/mxfp4fast/`](csrc_ext/mxfp4fast/): MXFP4 weight-streaming decode GEMM ported for
    TP3 (`N_LOCAL=768`) and TP4 (`N_LOCAL=576`) from `Morrowmake/vllm-cmp170hx` (`dsv4_moe`).
  - [`overlay/`](overlay/): Python overlay files modifying `vllm` and `vllm_sm80` (Apache-2.0;
    retains original copyright/licence headers from vLLM, Morrowmake `vllm-sm80`, and `GNmac-lab`).
  - [`encode/fitq/fitq_upstream_speedups.patch`](encode/fitq/fitq_upstream_speedups.patch):
    Bit-exact encoder speedup patch (`pmfast32.cu`, `twosided.py`, `rounding.py`, `deepseek_v41.py`)
    against `Morrowmake/fitq` (`ab9047b`, Apache-2.0).
- **MIT:**
  - Launcher scripts (`serve.sh`, `start.sh`, `stop.sh`, `docker/build.sh`), `tools/`, `profiles/`,
    documentation, and original encoding orchestration scripts in `encode/`.

## Upstream components built into the Docker image

| Component | Pinned Commit / Digest | Licence | Role | Modified here |
|---|---|---|---|---|
| [vLLM](https://github.com/vllm-project/vllm) (`vllm/vllm-openai:v0.35.0-x86_64`) | `sha256:6c27307d…` (precompiled wheel `5799338f25`, Marlin `c62590e0`) | Apache-2.0 | Base container, CUDA/PyTorch/Triton/FlashInfer runtime, precompiled vLLM ops, deterministic Marlin source | Yes, via `overlay/` + `csrc_ext/mxfix/` |
| [kprinssu/vllm-170hx](https://github.com/kprinssu/vllm-170hx) (`main`) | `e08c147b9298e5008d9d0ee82846b4d694ba5e58` | Apache-2.0 | V2 model runner fork (`vllm-main`) with `sm_80` / DeepSeek-V4.1 / NVFP4 / Hagane MoE configs & LMCache SW patch | Yes, via `overlay/vllm/` (TP3 head/vocab pad, `cap_drafts` / `RejectionSampler` `invalid_drafts` fix, chunked/serialized CPU KV offload pinning, custom all-reduce & `_custom_ops`) |
| [kprinssu/vllm-170hx](https://github.com/kprinssu/vllm-170hx) / Morrowmake `vllm-sm80` (`kp/plugin-937ab3837e`) | `8b9ac040c8887fcdba02e5fa3ace01d6a531ae45` | Apache-2.0 (with MIT portions in `/opt/vllm-sm80-licenses`) | `vllm-sm80` Ampere plugin, native `_exl3_C` & `_ampere_marlin_C` extensions, fused DS4.1 attention/mHC/router/Engram/DSpark adaptive depth | Yes, via `overlay/vllm_sm80/` (TP3 ring3/kPair/CeRing all-reduce, standalone FITQ 1.0 runtime + MXFP4 hybrid loader, FP8 GEMV dense linear, vision host offload, fair prefill/decode chunking, `dspark_row_mask_conf` fix) |
| [LMCache](https://github.com/LMCache/LMCache) | `0.5.9` | Apache-2.0 | Optional external KV cache tiering (with Hagane sliding-window block rounding patch) | Yes, via `patch_sw_round_up.py` |
| [AlexBrandes/vllm](https://github.com/AlexBrandes/vllm) (`plugin` branch) | `0342f80` | Apache-2.0 | Upstream `sm_80` INT8 Tensor Core IMMA MoE kernel template lineage (`csrc_ext/fitq/NOTICE.upstream`) | Yes: rewritten as standalone FITQ 1.0 (`t2..t6`, `rot_in 128..1024`, ABI v2); A4NX codebook/runtime removed in v5 |
| [Morrowmake/vllm-cmp170hx](https://github.com/Morrowmake/vllm-cmp170hx) | `a0c57b5` (plus `dsv4_moe`) | Apache-2.0 | `dsv4_moe` MXFP4 fast decode kernel foundation (`csrc_ext/mxfp4fast/`) & `vllm-sm80` upstream lineage | Yes: instantiated for TP3 `N_LOCAL=768` & TP4 `N_LOCAL=576` |
| [turboderp-org/exllamav3](https://github.com/turboderp-org/exllamav3) | `d3739fd` | MIT | EXL3 trellis packing, codebooks & Hadamard conventions (adapted inside `vllm-sm80`) | Via `vllm-sm80` (`/opt/vllm-sm80-licenses/exl3/`) |
| [CurtisAccelerate/DeepSeekv41-Flash-EXL3-TC-MoE](https://github.com/CurtisAccelerate/DeepSeekv41-Flash-EXL3-TC-MoE) | `88eb6e1` | Apache-2.0 | Hidden-5120 lane shape (adapted in `vllm-sm80`) & hybrid `quantization_config.json` layout | Via `vllm-sm80` (`/opt/vllm-sm80-licenses/exl3/NOTICE`) |
| [GNmac-lab/deepseek-v41-flash-1017-cmp170hx](https://github.com/GNmac-lab/deepseek-v41-flash-1017-cmp170hx) | `bbaf367` / `cad5cc6` | MIT | E4M3 `wo_a` grouped decode & CMP 170HX DS4.1 engineering ideas (adapted in `vllm-sm80`) | Via `vllm-sm80` |
| [DeepSeek / DeepGEMM](https://github.com/vllm-project/DeepGEMM) & [Flash Linear Attention](https://github.com/fla-org/flash-linear-attention) | — | MIT | Sparse-MLA MQA logits & FLA kernel adaptations inside `vllm-sm80` | Via `vllm-sm80` |
| [Morrowmake/fitq](https://github.com/Morrowmake/fitq) | `ab9047b` (FITQ 1.0) | Apache-2.0 | Offline FITQ 1.0 `SyAv` codebook & two-sided Fisher `H_out` + routed-blend `H_in` encoder (used to produce all 40 FITQ shards) | Yes: `encode/fitq/fitq_upstream_speedups.patch` |
| [AlexBrandes/exllamav3](https://github.com/AlexBrandes/exllamav3) (`a4nx` branch) | `6cfd44b` / `d3a7e6b` | MIT | Archived offline A4NX trellis encoder (no longer built or supported in v5) | Yes: `encode/q4n_det.py` |

Full third-party source notices bundled by `vllm-sm80` are preserved inside the image at
`/opt/vllm-sm80-licenses/` and `/opt/vllm-ampere-next/licenses/`.

## Weights downloaded by `tools/download.sh` (not stored in this Git repo)

| Weight Source | Licence | Contents |
|---|---|---|
| [deepseek-ai/DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) (`1bae0e10`) | MIT | Native FP8 dense/attention/shared/LM head, BF16 vision tower, native MXFP4 DSpark MTP drafter, native MXFP4 routed-expert layers (`9, 24, 25, 26, 28, 29` for `hyb6mx-14t3`; plus `35` for `r1-fitq33`), tokenizer, and 189 GiB Engram n-gram tables (shards 47–48) |
| [Mbelli1/DeepSeek-V4.1-Flash-1017-FITQ-3.0bpw](https://huggingface.co/Mbelli1/DeepSeek-V4.1-Flash-1017-FITQ-3.0bpw) | MIT | All 40 custom FITQ 1.0 `SyAv` uniform `3.0 bpw` (`t3`) routed-expert shards (`L00–L39`, `190.50 GiB`, `15,360` experts), encoded directly from DeepSeek's original MXFP4 weights using two-sided Fisher `H_out` + routed-blend `H_in` (`hyb6mx-14t3` `t3` source & standalone `all40-t3`) |
| [Mbelli1/DeepSeek-V4.1-Flash-1017-FITQ-3.0bpw-3x80GB](https://huggingface.co/Mbelli1/DeepSeek-V4.1-Flash-1017-FITQ-3.0bpw-3x80GB) | MIT | 33 custom FITQ 1.0 `SyAv` routed-expert shards (`27 × 2.5d3.0` + `6 × 3.0`, `142.92 GiB`), encoded directly from DeepSeek's original MXFP4 weights using two-sided Fisher `H_out` + routed-blend `H_in` (`hyb6mx-14t3` `2.5d3.0` source & `r1-fitq33`) |
