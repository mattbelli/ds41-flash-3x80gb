#!/usr/bin/env python3
"""patch_moe_tp_experts.py SITE_PACKAGES [--check]

dsv41 TP3 (found by the CPU construction test, 2026-11-24): DeepseekV4MoE._init_fused_moe_experts
(vllm/models/deepseek_v4/nvidia/model.py, shared by the V4.1 target and the DSpark drafter) asserts
`n_physical_experts % tp_size == 0` and derives a per-rank expert range from it. The target has 384 experts (fine at
3 ranks); the DSpark drafter has 128, so the drafter would fail at TP3 right after the target loads:
  AssertionError: n_physical_experts=128 must be divisible by tp_size=3. Adjust num_redundant_experts.

Under pure tensor parallelism (enable_expert_parallel off, as served) FusedMoE does not split experts over ranks: every
rank holds every expert and shards the intermediate dimension (768 of 2304 at TP3). The range computed here is only
read back as EPLB metadata (extract_moe_parameters -> num_local_physical_experts), and EPLB is off. So when the count
does not divide and expert parallelism is off, this patch keeps all experts local (range 0..n), which is what the
layer really holds. TP4 (128 % 4 == 0, 384 % 4 == 0) and expert-parallel runs keep the stock assert and split.
DSV41_TP_EXPERTS_ANY=0 restores the stock code. Anchor must match exactly once; idempotent."""
import sys

MARK = "# dsv41 TP3 experts (gnmac-v41/tp3/experts)"
ANCHOR = """        self.n_physical_experts = self.n_logical_experts + self.n_redundant_experts
        assert self.n_physical_experts % self.tp_size == 0, (
            f"n_physical_experts={self.n_physical_experts} must be divisible by "
            f"tp_size={self.tp_size}. Adjust num_redundant_experts."
        )
        self.n_local_physical_experts = self.n_physical_experts // self.tp_size
        self.n_local_experts = self.n_local_physical_experts
        self.experts_start_idx = self.tp_rank * self.n_local_experts
"""
ADD = f"""        self.n_physical_experts = self.n_logical_experts + self.n_redundant_experts
        {MARK}: without expert parallelism FusedMoE keeps every expert on every
        # rank (it shards the intermediate), so a count the ranks do not divide (DSpark 128 at TP3) is fine there
        import os as _dsv41_os
        _dsv41_all_local = (self.n_physical_experts % self.tp_size != 0
                            and not parallel_config.enable_expert_parallel
                            and _dsv41_os.environ.get("DSV41_TP_EXPERTS_ANY", "1") != "0")
        assert _dsv41_all_local or self.n_physical_experts % self.tp_size == 0, (
            f"n_physical_experts={{self.n_physical_experts}} must be divisible by "
            f"tp_size={{self.tp_size}}. Adjust num_redundant_experts."
        )
        self.n_local_physical_experts = self.n_physical_experts // (1 if _dsv41_all_local else self.tp_size)
        self.n_local_experts = self.n_local_physical_experts
        self.experts_start_idx = 0 if _dsv41_all_local else self.tp_rank * self.n_local_experts
"""


def main():
    sp = sys.argv[1]
    check = "--check" in sys.argv
    p = f"{sp}/vllm/models/deepseek_v4/nvidia/model.py"
    s = open(p).read()
    if MARK in s:
        print("tp-experts: already patched")
        return 0
    if s.count(ANCHOR) != 1:
        print(f"tp-experts: anchor matched {s.count(ANCHOR)} times in {p}")
        return 1
    if check:
        print("tp-experts: anchor ok (not applied)")
        return 0
    open(p, "w").write(s.replace(ANCHOR, ADD))
    print("tp-experts: applied")
    return 0


sys.exit(main())
