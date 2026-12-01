#!/usr/bin/env python3
"""patch_vocab_pad.py SITE_PACKAGES [--check]

dsv41 TP3 (2026-11-24, after window 3 failed with "AssertionError: 129280 is not divisible by 3"): vLLM pads a
vocab-parallel embedding / LM head to a multiple of 64 rows and then splits it evenly over the TP ranks. 129,280 is a
multiple of 64 and of 4, so TP4 never pads; it is not a multiple of 3, so TP3 asserts in
vocab_range_from_global_vocab_size.

This patch widens the padding to lcm(64, tp) = 192 rows only when the stock padding would not split evenly, i.e.
only where stock vLLM raises. TP3: 129,280 -> 129,408 rows, 43,136 per rank; rank 2 holds 43,008 real rows and 128
zero rows. TP1 / TP2 / TP4 / TP8 are unchanged (the condition is false). DSV41_VOCAB_PAD=0 restores the stock code.

Why no padded row can be sampled or change a result (checked in code, see REPORT.md "audit"):
  - weight_loader copies the real rows and zero-fills the rest; embedding lookups mask ids outside
    [org_vocab_start, org_vocab_end) (real rows only);
  - LogitsProcessor._get_logits gathers and truncates to org_vocab_size (129,280) before any sampler;
  - get_top_tokens (DSV41_GREEDY_ARGMAX) sets the shard's num_org_vocab_padding columns to -inf before its argmax;
  - the DSpark sharded draft argmax slices local[:, :org_end - org_start] (real columns) before its max, and its FP8
    head copy clamps the block scale (zero rows quantize to 0, no NaN);
  - dspark_noise_token_id 128,799 and every special token are real rows.
Anchor must match exactly once; idempotent."""
import sys

MARK = "# dsv41 TP3 vocab pad (gnmac-v41/tp3/vocab)"
ANCHOR = ("        self.num_embeddings = num_embeddings\n"
          "        self.padding_size = padding_size\n")
ADD = ("        self.num_embeddings = num_embeddings\n"
       f"        {MARK}: widen the padding to lcm(padding, tp) only when the\n"
       "        # stock padding would not split evenly over the ranks (stock vLLM asserts there; 129280 at TP3 -> 129408)\n"
       "        import math as _dsv41_math\n"
       "        import os as _dsv41_os\n"
       "        if (self.tp_size > 1 and _dsv41_os.environ.get(\"DSV41_VOCAB_PAD\", \"1\") != \"0\"\n"
       "                and (pad_vocab_size(org_num_embeddings or num_embeddings, padding_size) % self.tp_size\n"
       "                     or pad_vocab_size(num_embeddings, padding_size) % self.tp_size)):\n"
       "            padding_size = _dsv41_math.lcm(padding_size, self.tp_size)\n"
       "        self.padding_size = padding_size\n")


def main():
    sp = sys.argv[1]
    check = "--check" in sys.argv
    p = f"{sp}/vllm/model_executor/layers/vocab_parallel_embedding.py"
    s = open(p).read()
    if MARK in s:
        print("vocab-pad: already patched")
        return 0
    if s.count(ANCHOR) != 1:
        print(f"vocab-pad: anchor matched {s.count(ANCHOR)} times in {p}")
        return 1
    if check:
        print("vocab-pad: anchor ok (not applied)")
        return 0
    open(p, "w").write(s.replace(ANCHOR, ADD))
    print("vocab-pad: applied")
    return 0


sys.exit(main())
