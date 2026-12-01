"""patch_custom_ops.py <vllm/_custom_ops.py>: route moe_wna16_marlin_gemm to /opt/mxfix/mxfix_op.py when DSV41_MXFP4_DET=1
(off by default: vLLM's op, unchanged behaviour). Idempotent."""
import sys
p = sys.argv[1]; s = open(p).read()
MARK = "# [mxfix] deterministic MXFP4 Marlin"
if MARK in s:
    print("already patched"); sys.exit(0)
a = s.index("def moe_wna16_marlin_gemm(")
b = s.index(") -> torch.Tensor:\n", a) + len(") -> torch.Tensor:\n")
hook = f"""    {MARK} (DSV41_MXFP4_DET=1; /opt/mxfix/mxfix_op.py)
    if _mxfix_op is not None and _mxfix_op.covered(input, a_scales, g_idx, perm, is_k_full, b_q_type, size_m, b_qzeros):
        return _mxfix_op.gemm(input, output, b_qweight, b_bias, b_scales, global_scale, b_qzeros, workspace,
                              sorted_token_ids, expert_ids, num_tokens_past_padded, topk_weights, moe_block_size, top_k,
                              mul_topk_weights, b_q_type, size_m, size_n, size_k, use_atomic_add, use_fp32_reduce,
                              is_zp_float, thread_k, thread_n, blocks_per_sm)
"""
s = s[:b] + hook + s[b:]
s = s.replace("\ndef moe_wna16_marlin_gemm(", f"""
{MARK}: loaded only when switched on
import os as _mxfix_os
_mxfix_op = None
if _mxfix_os.environ.get("DSV41_MXFP4_DET", "0") == "1":
    import importlib.util as _mxfix_ilu
    _mxfix_spec = _mxfix_ilu.spec_from_file_location("mxfix_op", "/opt/mxfix/mxfix_op.py")
    _mxfix_op = _mxfix_ilu.module_from_spec(_mxfix_spec); _mxfix_spec.loader.exec_module(_mxfix_op)


def moe_wna16_marlin_gemm(""", 1)
open(p, "w").write(s); print("patched")
