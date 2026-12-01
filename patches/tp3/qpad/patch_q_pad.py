#!/usr/bin/env python3
"""patch_q_pad.py SITE_PACKAGES [--check]

TP3 window 4 (2026-11-24 15:28 UTC): the model loaded on all three ranks, then the first forward failed in vLLM's
compiled op `fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert`:
    unsupported num_heads_q_padded=24 (compiled instantiations: 8, 16, 32, 64, 128)
The Ampere attention class inherits the ROCm class's `get_padded_num_q_heads`, which returns the local head count
unchanged: 16 at TP4 and 64 at TP1 are compiled sizes, 24 (72 padded heads / 3 ranks) is not.

Fix, using the stack's own padding mechanism (attention.py allocates q / output / attn_sink at `padded_heads`, fills
the first `n_local_heads`, leaves the sink of the padding slots at -inf, and slices the output back): the Ampere class
rounds the padded q head count up to the next compiled size. 16 and 64 map to themselves, so TP4 and PP are unchanged.
The sliced output is made contiguous before the output projection, because its CUDA / FP8 paths take the buffer as
laid out (a no-op when nothing was padded). Idempotent; each anchor must match exactly once.
"""
import sys

MARK = "# dsv41 tp3 q-pad (gnmac-v41/tp3/qpad)"
A1 = "    backend_cls = DeepseekV41AmpereMLASparseBackend\n    swa_backend_cls = DeepseekV41AmpereSparseSWABackend\n"
N1 = A1 + f"""
    {MARK}: the fused q-norm / RoPE / KV-insert op is compiled for these q head counts only
    @classmethod
    def get_padded_num_q_heads(cls, num_heads: int) -> int:
        for _s in (8, 16, 32, 64, 128):
            if num_heads <= _s:
                return _s
        raise ValueError(f"DeepSeek V4.1 Ampere attention: {{num_heads}} q heads per rank is above the compiled 128")
"""
A2 = "    def _o_proj(self, o, positions):\n"
N2 = A2 + f"""        {MARK}: o is o_padded[:, :n_local_heads]; contiguous again when heads were padded
        if not o.is_contiguous():
            o = o.contiguous()
"""

def main():
    sp = sys.argv[1]; check = "--check" in sys.argv
    p = f"{sp}/vllm/models/deepseek_v4_1/ampere/ampere_sparse.py"
    s = open(p).read()
    if MARK in s:
        print("q-pad: already patched"); return 0
    for a in (A1, A2):
        if s.count(a) != 1:
            print(f"q-pad: anchor matched {s.count(a)} times: {a.splitlines()[0]!r}"); return 1
    if check:
        print("q-pad: anchors ok (not applied)"); return 0
    open(p, "w").write(s.replace(A1, N1).replace(A2, N2)); print("q-pad: applied"); return 0

sys.exit(main())
