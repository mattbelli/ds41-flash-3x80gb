#!/usr/bin/env python3
"""patch_mxfp4_fast_decode.py SITE_PACKAGES [--check]

ds41-opt3 (opt3-mxfp4) Task 2: DSV41_MXFP4_FAST_DECODE=1 routes Marlin MXFP4 MoE calls with M <= 32 rows to
/opt/dsv41-mxfp4-fast/dsv41_mxfp4_fast.py (+ _dsv41_mxfp4_fast_C.abi3.so). Default off: the module is not even
imported, every patched site takes the original path. Two sites:
  vllm/model_executor/layers/fused_moe/experts/marlin_moe.py
      module prologue: import the fast module only when DSV41_MXFP4_FAST_DECODE=1
      fused_marlin_moe: after moe_align_block_size, eligible calls run the fast kernels and hand their [M*topk, K]
      output to the unchanged moe_sum; everything else runs _fused_marlin_moe as before (the deterministic
      _mxfix_C kernel under DSV41_MXFP4_DET=1)
  vllm/model_executor/layers/quantization/mxfp4.py
      Mxfp4MoEMethod._setup_kernel, right after the staged Marlin repack: register(layer) = one-time e8m0 range
      check + library load + capture counters (load time, outside CUDA-graph capture)
Each anchor must match exactly once; idempotent; --check only verifies.
"""
import os
import sys

MARK = "[dsv41-mxfp4-fast]"
MARLIN = "vllm/model_executor/layers/fused_moe/experts/marlin_moe.py"
MXFP4 = "vllm/model_executor/layers/quantization/mxfp4.py"

MARLIN_EDITS = [
    ("prologue", '''

def _fused_marlin_moe(
''', f'''

# {MARK} DSV41_MXFP4_FAST_DECODE=1: weight-streaming MXFP4 decode GEMMs for <= 32 rows (loaded only when on)
import os as _dsv41_os

_dsv41_fast = None
if _dsv41_os.environ.get("DSV41_MXFP4_FAST_DECODE", "0") == "1":
    import importlib.util as _dsv41_ilu
    import sys as _dsv41_sys

    _dsv41_spec = _dsv41_ilu.spec_from_file_location(
        "dsv41_mxfp4_fast",
        _dsv41_os.environ.get("DSV41_MXFP4_FAST_PY", "/opt/dsv41-mxfp4-fast/dsv41_mxfp4_fast.py"),
    )
    _dsv41_fast = _dsv41_ilu.module_from_spec(_dsv41_spec)
    _dsv41_spec.loader.exec_module(_dsv41_fast)
    _dsv41_sys.modules["dsv41_mxfp4_fast"] = _dsv41_fast


def _fused_marlin_moe(
'''),
    ("dispatch", '''    assert activation is not None
    moe_output = _fused_marlin_moe(
        hidden_states=hidden_states,
''', f'''    assert activation is not None
    moe_output = None
    # {MARK} small batches: same Marlin-packed weights, _dsv41_mxfp4_fast_C GEMMs, same activation / moe_sum
    if _dsv41_fast is not None and _dsv41_fast.eligible(
        hidden_states=hidden_states, w1=w1, w2=w2, w1_scale=w1_scale, w2_scale=w2_scale,
        topk_weights=topk_weights, quant_type=quant_type, bias1=bias1, bias2=bias2,
        global_scale1=global_scale1, global_scale2=global_scale2,
        input_global_scale1=input_global_scale1, input_global_scale2=input_global_scale2,
        w1_zeros=w1_zeros, w2_zeros=w2_zeros, g_idx1=g_idx1, g_idx2=g_idx2,
        sort_indices1=sort_indices1, sort_indices2=sort_indices2, expert_map=expert_map,
        apply_router_weight_on_input=apply_router_weight_on_input, block_size_m=block_size_m,
        input_dtype=input_dtype, is_k_full=is_k_full, activation=activation,
        intermediate_cache13=intermediate_cache13, intermediate_cache2=intermediate_cache2, topk=topk,
    ):

        def _dsv41_activate(h, act_in):  # exactly _fused_marlin_moe's activation call
            if activation_func is None:
                apply_moe_activation(
                    activation, h, act_in,
                    activation_config=ApplyMoEActivationConfig() if activation_config is None else activation_config,
                    topk_ids=topk_ids, expert_map=expert_map,
                )
            else:
                activation_func(activation, h, act_in, topk_ids=topk_ids, expert_map=expert_map)

        moe_output = _dsv41_fast.run(
            hidden_states=hidden_states, w1=w1, w2=w2, w1_scale=w1_scale, w2_scale=w2_scale,
            topk_weights=topk_weights, topk_ids=topk_ids, sorted_token_ids=sorted_token_ids,
            expert_ids=expert_ids, num_tokens_post_padded=num_tokens_post_padded,
            intermediate_cache13=intermediate_cache13, intermediate_cache2=intermediate_cache2,
            activate=_dsv41_activate,
        )
    if moe_output is not None:
        moe_output = moe_output.view(-1, topk, K)
    else:
      moe_output = _fused_marlin_moe(
        hidden_states=hidden_states,
'''),
]

MXFP4_EDITS = [
    ("register", '''            prepare_marlin_mxfp4_moe_staged(layer)
''', f'''            prepare_marlin_mxfp4_moe_staged(layer)
            # {MARK} one-time e8m0 range check / library load for the fast decode path (load time)
            from vllm.model_executor.layers.fused_moe.experts import marlin_moe as _dsv41_mm

            if _dsv41_mm._dsv41_fast is not None:
                _dsv41_mm._dsv41_fast.register(layer)
'''),
]

FILES = [(MARLIN, MARLIN_EDITS), (MXFP4, MXFP4_EDITS)]


def _marks(edits) -> int:
    return sum(new.count(MARK) for _, _, new in edits)


def main() -> int:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if len(args) != 1:
        print(__doc__)
        return 2
    sp, check = args[0], "--check" in sys.argv
    plan = []
    for rel, edits in FILES:
        path = os.path.join(sp, rel)
        s = open(path).read()
        n = s.count(MARK)
        if n:
            if n != _marks(edits):
                print(f"mxfp4-fast: {rel}: {n} markers, expected {_marks(edits)} (partial or foreign patch)")
                return 1
            print(f"mxfp4-fast: {rel}: already patched ({n} markers)")
            continue
        for name, old, _ in edits:
            c = s.count(old)
            if c != 1:
                print(f"mxfp4-fast: {rel}: anchor '{name}' matched {c} times")
                return 1
        plan.append((path, rel, s, edits))
    if check:
        print(f"mxfp4-fast: anchors ok in {[p[1] for p in plan]} (not applied)" if plan else "mxfp4-fast: patched")
        return 0
    for path, rel, s, edits in plan:
        for _, old, new in edits:
            s = s.replace(old, new, 1)
        open(path, "w").write(s)
        print(f"mxfp4-fast: {rel}: patched ({_marks(edits)} markers)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
