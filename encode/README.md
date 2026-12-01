# Encoding the 33 A4NX Shards (Reproducibility)

You do **not** need to run these scripts to use this recipe — `./tools/download.sh` pulls the pre-encoded 33 A4NX shards directly from Hugging Face. These scripts document and reproduce how every shard in `Mbelli1/DeepSeek-V4.1-Flash-1017-A4NX-3.0bpw-3x80GB` was built.

## Pipeline Overview

1. **Source weights:** every layer was encoded directly from DeepSeek's original `MXFP4` routed experts (dequantized exactly from `E2M1 + E8M0` to FP32/BF16), never re-quantized from an already-quantized `mul1` checkpoint.
2. **Real Hessian capture:** 250 × 2,048 calibration rows (`512,000` tokens) using `exllamav3`'s default diverse mix (`c4`, `code`, `multilingual`, `technical`, `wiki`, `tiny`, `random`) with zero 12-word overlap with our 40-text KL suite, plus 24 × 2,048 held-out rows (`12,288` sampled held-out activations per layer).
   - Gate (`w1`) and up (`w3`) share each layer's full 512K-token Hessian `H_L`.
   - Down (`w2`) uses per-expert `a^T a` over 64,000 sampled rows passed through each expert's *original* MXFP4 gate/up with `swiglu_limit=10.0`.
3. **Deterministic A4NX Viterbi encoder (`a4nx_encode_real.py` + `q4n_det.py`):**
   - Built on `AlexBrandes/exllamav3` (`a4nx` branch) with `EXL3_Q4N_BEAM=128`, `EXL3_Q4N_SCALE_BEAM=16`, `apply_out_scales=True` (`out_scales always`), and `L = 32 − KV` (`22` at 2.5 bpw, `20` at 3.0 bpw).
   - `q4n_det.py` patches `q4n_quant.cu` with an order-independent warp ballot scan (`Q4N_DETERMINISTIC=1`) replacing `atomicAdd` tie compaction, making encodes bit-identical across runs, cards, and stop/resume boundaries.
   - Split-rate layers use `--bpw 2.5 --bpw-down 3.0` (`27` layers); uniform layers use `--bpw 3.0` (`6` layers).
4. **Verification gate (`check_layer.py` + `assemble_layer.py`):**
   - Every single one of the `384 × 33 = 12,672` encoded experts was independently decoded and checked on `12,288` held-out rows against original MXFP4 (0 non-finite values, 0 bad experts, whole-expert gain in `[0.80, 1.05]`).

## Files

| File | Purpose |
|---|---|
| `a4nx_encode_real.py` | Resumable per-layer A4NX encoder (`--bpw` and optional `--bpw-down`), 16 experts per block |
| `q4n_det.py` | Order-independent ballot scan patch for `exllamav3`'s `q4n_quant.cu` (`Q4N_DETERMINISTIC=1`) |
| `check_layer.py` | Per-layer held-out verification gate across all 384 experts |
| `assemble_layer.py` | Assembles 24 verified 16-expert blocks into a single `L<LL>-<tag>.safetensors` shard + manifest |
