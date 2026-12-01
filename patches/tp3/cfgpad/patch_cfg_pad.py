#!/usr/bin/env python3
"""patch_cfg_pad.py SITE_PACKAGES [--check]

TP3 head padding as a property of the config class, switched by the environment (2026-11-24, after two window
failures): `--hf-overrides` cannot do it. A nested {"text_config": {...}} override replaces the (absent) text_config
attribute with a bare dict, and a flat dict override reaches only the TARGET ModelConfig: SpeculativeConfig builds the
DSpark drafter's ModelConfig without dict overrides ("Dict overrides stay target-only"), so the drafter still saw 64
heads and vLLM refused tensor-parallel-size 3.

With DSV41_TP_PAD_GROUPS=9 in the environment, DeepseekV41Config pads itself at construction: o_groups 8 -> 9,
num_attention_heads 64 -> 72, and dsv41_ckpt_o_groups = 8 (what tp3/dsv41_tp_pad.py reads to pad the checkpoint
tensors). Target and drafter configs both come from this class, so both see the padded shape. Without the variable
(or when it is not larger than the checkpoint's o_groups) nothing changes. Idempotent; anchor must match exactly once.
"""
import sys

MARK = "# dsv41 tp-pad (gnmac-v41/tp3/cfgpad)"
ANCHOR = "        self.mm_prefix_span_leading_pad_modulus = 2 if vision_n_layers > 0 else 0\n"
ADD = ANCHOR + f"""        {MARK}: pad the attention to DSV41_TP_PAD_GROUPS output groups
        import os as _os
        _pg = int(_os.environ.get("DSV41_TP_PAD_GROUPS", "0") or 0)
        _og = getattr(self, "o_groups", None)
        if _pg and _og and _pg > _og and not getattr(self, "dsv41_ckpt_o_groups", None):
            _hpg = self.num_attention_heads // _og
            assert _hpg * _og == self.num_attention_heads, (self.num_attention_heads, _og)
            self.dsv41_ckpt_o_groups = _og
            self.o_groups = _pg
            self.num_attention_heads = _hpg * _pg
"""

def main():
    sp = sys.argv[1]; check = "--check" in sys.argv
    p = f"{sp}/vllm/transformers_utils/configs/deepseek_v41.py"
    s = open(p).read()
    if MARK in s:
        print("cfg-pad: already patched"); return 0
    if s.count(ANCHOR) != 1:
        print(f"cfg-pad: anchor matched {s.count(ANCHOR)} times in {p}"); return 1
    if check:
        print("cfg-pad: anchor ok (not applied)"); return 0
    open(p, "w").write(s.replace(ANCHOR, ADD)); print("cfg-pad: applied"); return 0

sys.exit(main())
