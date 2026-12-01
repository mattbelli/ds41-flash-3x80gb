#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""TP3 stage (prepared, not run): pad DeepSeek-V4.1-Flash attention from 64 heads / 8 output groups to 72 / 9 so
vLLM can split it 3 ways (24 heads / 3 groups per rank). Applied to the serving image's site-packages, after the
recipe's own patches (same anchor-and-assert style).

Why a patch and not only --hf-overrides: vLLM's TP check (vllm/config/model.py, verify_with_parallel_config:
`total_num_attention_heads % tensor_parallel_size != 0` -> ValueError) reads hf_text_config.num_attention_heads,
so the override to 72 / 9 gets past it and sizes every attention module for 72 heads; but the checkpoint still holds
64 heads, so the loaders must pad wq_b / wo_a / wo_b / attn_sink (and their FP8 block scales) as they stream in.
This script:
  1. copies dsv41_tp_pad.py to <site-packages>/hybrid/dsv41_tp_pad.py
  2. target loader  (vllm/models/deepseek_v4_1/nvidia/model.py, DeepseekV4Model.load_weights): pads each tensor
     right after the PP shadow-name remap, before any TP slicing
  3. drafter loader (vllm/models/deepseek_v4_1/nvidia/dspark.py, load_weights): same, after the mtp-name remap
Start the server with:
  --tensor-parallel-size 3 --hf-overrides '{"text_config": {"num_attention_heads": 72, "o_groups": 9,
                                            "dsv41_ckpt_o_groups": 8}}'
Without dsv41_ckpt_o_groups in the config the hook is a no-op (TP4 / PP unchanged).
usage: patch_tp3_pad.py <site-packages dir> [--check]   (--check: report whether the anchors match, write nothing)"""
import shutil
import sys
from pathlib import Path

SP = Path(sys.argv[1])
CHECK = "--check" in sys.argv[2:]
HERE = Path(__file__).resolve().parent
MARK = "_dsv41_tp_pad("
IMPORT = "from hybrid.dsv41_tp_pad import pad_from_config as _dsv41_tp_pad  # dsv41 TP3 head padding\n"

EDITS = {
    "vllm/models/deepseek_v4_1/nvidia/model.py": [
        ("        for name, loaded_weight in weights:\n"
         "            name = _dsv41_remap_shadow_weight_name(name, self._pp_plan.shadow_ids)\n",
         "        for name, loaded_weight in weights:\n"
         "            name = _dsv41_remap_shadow_weight_name(name, self._pp_plan.shadow_ids)\n"
         "            loaded_weight = _dsv41_tp_pad(name, loaded_weight, self.config)\n"),
    ],
    "vllm/models/deepseek_v4_1/nvidia/dspark.py": [
        ("            mapped = self._remap_dspark_name(name)\n"
         "            if mapped is None:\n"
         "                continue\n"
         "            name = mapped\n",
         "            mapped = self._remap_dspark_name(name)\n"
         "            if mapped is None:\n"
         "                continue\n"
         "            name = mapped\n"
         "            loaded_weight = _dsv41_tp_pad(name, loaded_weight, self.config)\n"),
    ],
}

ok = True
for rel, pairs in EDITS.items():
    p = SP / rel
    s = p.read_text()
    if MARK in s:
        print("already patched", rel)
        continue
    for old, new in pairs:
        n = s.count(old)
        print(f"{'ok  ' if n == 1 else 'MISS'} {rel}: anchor found {n}x")
        ok &= n == 1
        s = s.replace(old, new)
    # import after the module docstring / __future__ imports: put it before the first top-level 'import torch'
    i = s.find("\nimport torch\n")
    assert i >= 0, rel
    s = s[: i + 1] + IMPORT + s[i + 1:]
    if not CHECK and ok:
        p.write_text(s)
        print("patched", rel)
if not ok:
    sys.exit("anchors did not match: nothing written for the failing file(s)")
if not CHECK:
    (SP / "hybrid").mkdir(exist_ok=True)
    shutil.copy(HERE / "dsv41_tp_pad.py", SP / "hybrid" / "dsv41_tp_pad.py")
    print("copied dsv41_tp_pad.py ->", SP / "hybrid")
