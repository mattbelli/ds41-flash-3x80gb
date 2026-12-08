# Notices and Licences

This repository's own scripts, configuration files, documentation, and original patches are
MIT-licensed (see [LICENSE](LICENSE)), **except** files that modify or derive from
upstream copyleft or Apache-2.0 projects as listed below:

- **AGPL-3.0-only:** Patches modifying `vcruz305/vllm-exl3` — specifically
  [`patches/tp3/custom-pack/`](patches/tp3/custom-pack/),
  [`patches/a4nx/patch_exl3_a4nx.py`](patches/a4nx/patch_exl3_a4nx.py),
  [`patches/a4nx/patch_exl3_fitq.py`](patches/a4nx/patch_exl3_fitq.py),
  [`patches/opt1/loadfast/`](patches/opt1/loadfast/), and the `vllm-exl3/` patches fetched
  from `GNmac-lab/deepseek-v41-flash-1017-cmp170hx` — inherit AGPL-3.0-only. The built
  Docker image therefore contains AGPL-3.0-only code. If you expose a server built from it
  over a network, AGPL-3.0 section 13 requires offering users the corresponding source (this
  repository plus the pinned upstream commits below).
- **Apache-2.0:**
  - [`patches/a4nx/`](patches/a4nx/) (`csrc/`, `patch_moe_prefill_fitq.py`, `LICENSE`, `NOTICE.upstream`, `licenses/`):
    A4NX routed-expert CUDA kernels adapted from `AlexBrandes/vllm` (`0342f80c51`), extended
    here with split-projection rate `2.5d3.0` (key `229`) and **FITQ 1.0 `SyAv`** decoding
    (`Codebook=5`, keys `261` / `262` / `357`, zero-VRAM `svh` sign-bit packing) implementing
    the `Morrowmake/fitq` 1.0 specification.
  - [`encode/fitq/fitq_upstream_speedups.patch`](encode/fitq/fitq_upstream_speedups.patch):
    Bit-exact encoder speedup patch (`pmfast32.cu`, `twosided.py`, `rounding.py`, `deepseek_v41.py`)
    against `Morrowmake/fitq` (`ab9047b`, Apache-2.0).
  - [`patches/opt3/mxfp4fast/`](patches/opt3/mxfp4fast/): MXFP4 weight-streaming decode GEMM
    ported for TP3 (`K=5120, N=1536` and `K=768, N=5120`) from `Morrowmake/vllm-cmp170hx`
    (`dsv4_moe/mxfp4_decode_v2.cu` and `mxfp4_decode.cu`).
  - [`patches/opt3/vision/`](patches/opt3/vision/): vision host-offload module and patcher
    for vLLM DeepSeek-V4.1.
  - [`patches/mxfix/`](patches/mxfix/): Marlin MoE WNA16 kernel sources from upstream vLLM
    (`c62590e0`) with a 4-line `-DMXFIX_DP` data-parallel determinism guard.
  - [`patches/tp3/ar3/`](patches/tp3/ar3/) and [`patches/tp3/ce3/`](patches/tp3/ce3/):
    3-rank PCIe IPC and copy-engine all-reduce extensions to FlashInfer and Morrowmake's
    copy-engine ring.

## Upstream components built into the Docker image

| Component | Pinned Commit / Digest | Licence | Role | Modified here |
|---|---|---|---|---|
| [vLLM](https://github.com/vllm-project/vllm) (`vllm/vllm-openai`) | `sha256:00d577a6…` (and `c62590e0` Marlin source) | Apache-2.0 | Engine base + deterministic Marlin MXFP4 | Yes, by patch |
| [GNmac-lab/deepseek-v41-flash-1017-cmp170hx](https://github.com/GNmac-lab/deepseek-v41-flash-1017-cmp170hx) | `cad5cc6` (v1.2.0 + PR #2) | MIT / AGPL-3.0 / Apache-2.0 | 4-card CMP 170HX sm_80 base patch stack | Yes (extended to TP3 + opt1–opt4) |
| [AlexBrandes/vllm](https://github.com/AlexBrandes/vllm) (`plugin` branch) | `0342f80` | Apache-2.0 | A4NX INT8 Tensor Core routed-expert kernels | Yes: TP3 `I=768`, 3.0 bpw, and split `2.5d3.0` (key `229`) |
| [AlexBrandes/exllamav3](https://github.com/AlexBrandes/exllamav3) (`a4nx` branch) | `6cfd44b` / `d3a7e6b` | MIT | A4NX trellis codebook & encoder (used offline to encode the 33 shards) | Yes: `Q4N_DETERMINISTIC=1` ballot scan, `sm_70` arch flag |
| [Morrowmake/fitq](https://github.com/Morrowmake/fitq) | `ab9047b` (FITQ 1.0) | Apache-2.0 | FITQ 1.0 `SyAv` codebook, two-sided Fisher `H_out` + routed-blend `H_in` converter (used offline to encode all 40 FITQ shards) | Yes: `fitq_upstream_speedups.patch` (bit-exact `pmfast32.cu` spill removal + `sm_70`/`sm_80`/`sm_89` speedups, `flip+chol+trsm`, GPU MXFP4 LUT dequant, `--gate-up-only` / `--reuse-down`) |
| [Morrowmake/vllm-cmp170hx](https://github.com/Morrowmake/vllm-cmp170hx) | `a0c57b5` (plus `dsv4_moe`) | Apache-2.0 | `moe_prefill_try`, `moe_v2_try`, CE all-reduce, `dsv4_moe` MXFP4 fast decode | Yes: instantiated for TP3 shapes |
| [zebgop-ops/dsv41reap-pp](https://github.com/zebgop-ops/dsv41reap-pp) | `138e748` | Apache-2.0 | sm_80 sparse attention, DSpark V1 proposer, Engram NVMe row store | Yes, via GNmac + TP3 patches |
| [kaka86mm/dsv41-flash-pp4-170hx](https://github.com/kaka86mm/dsv41-flash-pp4-170hx) | `950f4c0` | Apache-2.0 | sm_80 Engram FP8 / DSpark meta cache fixes | No |
| [turboderp-org/exllamav3](https://github.com/turboderp-org/exllamav3) | `v1.5.3` (`d3739fd`) | MIT | EXL3 kernel library | Yes, via GNmac patches |
| [vcruz305/vllm-exl3](https://github.com/vcruz305/vllm-exl3) | `223e246` | AGPL-3.0-only | EXL3 quantization plugin for vLLM | Yes: mixed MXFP4 + A4NX loader/dispatch |
| [CurtisAccelerate/DeepSeekv41-Flash-EXL3-TC-MoE](https://github.com/CurtisAccelerate/DeepSeekv41-Flash-EXL3-TC-MoE) | `88eb6e1` | Apache-2.0 | Base TC-MoE hook & hybrid checkpoint layout (`quantization_config.json` pattern) | Yes: TP3 `I=768` + workspace sizing |
| [flashinfer-ai/flashinfer](https://github.com/flashinfer-ai/flashinfer) | `v0.7.0.post1` (`946200d`) | Apache-2.0 | PCIe IPC all-reduce | Yes: 3-rank true-ring (`ar3`) |
| [HalfVulpes/Deepinfer-SM80](https://github.com/HalfVulpes/Deepinfer-SM80) | `2a828fc` | Apache-2.0 | sm_80 sparse-MLA decode & top-K combiner | Via GNmac patches |

## Weights downloaded by `tools/download.sh` (not stored in this Git repo)

| Weight Source | Licence | Contents |
|---|---|---|
| [deepseek-ai/DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) (`1bae0e10`) | MIT | Native FP8 dense/attention/shared/LM head, BF16 vision tower, native MXFP4 DSpark MTP drafter, native MXFP4 routed-expert layers (`9, 24, 25, 26, 28, 29` for v3 `hyb6mx-14t3`; plus `35` for v2/v1), tokenizer, and 189 GiB Engram n-gram tables (shards 47–48) |
| [Mbelli1/DeepSeek-V4.1-Flash-1017-FITQ-3.0bpw](https://huggingface.co/Mbelli1/DeepSeek-V4.1-Flash-1017-FITQ-3.0bpw) | MIT | All 40 custom FITQ 1.0 `SyAv` uniform `3.0 bpw` (`t3`) routed-expert shards (`L00–L39`, `190.50 GiB`, `15,360` experts), encoded directly from DeepSeek's original MXFP4 weights using two-sided Fisher `H_out` + routed-blend `H_in` (v3 `t3` source & standalone `all40-t3`) |
| [Mbelli1/DeepSeek-V4.1-Flash-1017-FITQ-3.0bpw-3x80GB](https://huggingface.co/Mbelli1/DeepSeek-V4.1-Flash-1017-FITQ-3.0bpw-3x80GB) | MIT | 33 custom FITQ 1.0 `SyAv` routed-expert shards (`27 × 2.5d3.0` + `6 × 3.0`, `142.92 GiB`), encoded directly from DeepSeek's original MXFP4 weights using two-sided Fisher `H_out` + routed-blend `H_in` (v3 `2.5d3.0` source & v2 `r1-fitq33`) |
| [Mbelli1/DeepSeek-V4.1-Flash-1017-A4NX-3.0bpw-3x80GB](https://huggingface.co/Mbelli1/DeepSeek-V4.1-Flash-1017-A4NX-3.0bpw-3x80GB) | MIT | 33 custom A4NX routed-expert shards (`27 × 2.5d3.0` + `6 × 3.0`, `142.92 GiB`), encoded directly from DeepSeek's original MXFP4 weights (legacy v1) |
