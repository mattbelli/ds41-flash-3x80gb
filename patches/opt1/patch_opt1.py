#!/usr/bin/env python3
"""Unified TP3 optimization patcher for ds41-cmp170hx:tp3-opt1 (layered on tp3-fair1).

All optimizations are cleanly anchored, idempotent, and switch-controlled:
  1. dsv41_split_reduce.py + dsv41_attn_slices.py:
       - Preserve candidate_blocks_buffer per slice alongside topk_indices_buffer (fixes Xid 31 bug).
       - Gate dsv41_attn_slices to pure-prefill steps (DSV41_ATTN_SLICES_PURE_PREFILL=1, default 1).
       - Lower ALIGN=128 and DSV41_SPLIT_MIN_ROWS=256 so contended 262-row fair slices overlap CE3 + TC MoE.
       - Default cuts: 1024 with attn_slices, 512,1536 without attn_slices (T>=1536), 2x even 128-aligned for 256..1023.
  2. dsv41_ce_ring.py:
       - Route eager medium/large TP3 all-reduces (>=25 rows, outside CUDA graphs and outside split-reduce _PEND)
         through CE3 owner-sum instead of falling back to NCCL (DSV41_CE_MEDIUM=1, default 1).
  3. dsv41_fair.py:
       - Separate solo vs. contended prefill_per_token EWMAs so 2048-row solo runs don't poison 256-row estimates.
  4. /opt/dsv41-tc-moe/exl3_tc_hook.py:
       - At intermediate==768, size workspace from 768 try kernels instead of max() with dead TP4 640 kernel
         (540.4 MiB -> 312.1 MiB at 2048 rows, or 276.1 MiB at 1024 rows; +228..264 MiB/card).
       - Only load/size v2_try when VLLM_EXL3_TC_MOE_V2=1.
  5. TP3 decode M<=16 cutoffs & configs (for 3-4 users = 18/20/24 rows):
       - dsv41_topk_meta.py: default DSV41_TOPK_META_MAX=24.
       - hybrid/dsv41_fp8_gemv.py + hybrid/dspark_proposer.py: MAX_M=32, dynamic BM=16/32, draft head <=32.
       - ampere/dsv41_wo_a.py + ampere/ampere_sparse.py: MAX_M=32, dynamic BM=16/32, G=3 config, cutoff <=24.
       - mxfp8/dsv41_fp8w.py: DSV41_FP8W_DUAL_BYTES (default 2 MiB; frees ~150 MiB/card duplicate Marlin weights
         on shared_down 5120x768).
"""
from __future__ import annotations

import sys
from pathlib import Path

SP = Path(sys.argv[1])
TC_HOOK = Path(sys.argv[2])
CHECK = "--check" in sys.argv
MARK = "dsv41-opt1"
FAILS: list[str] = []


def apply_edits(path: Path, pairs: list[tuple[str, str]], mark: str = MARK) -> None:
    src = path.read_text()
    if mark in src:
        print(f"already patched: {path}")
        return
    for idx, (old, new) in enumerate(pairs):
        n = src.count(old)
        if n != 1:
            FAILS.append(f"{path} edit #{idx}: anchor matched {n}x: {old[:90]!r}")
            return
        src = src.replace(old, new, 1)
    if CHECK:
        print(f"check OK: {path}")
        return
    path.write_text(src)
    print(f"patched: {path}")


# ---------------------------------------------------------------------------
# 1a. dsv41_split_reduce.py
# ---------------------------------------------------------------------------
sr_path = SP / "vllm/dsv41_variants_d/dsv41_split_reduce.py"
apply_edits(sr_path, [
    (
        "ALIGN = 512\n",
        "ALIGN = 128  # dsv41-opt1: allow 256-row contended fair slices to overlap CE3 + TC MoE\n",
    ),
    (
        "_TK: dict = {\"key\": None, \"stash\": {}}\n",
        "_TK: dict = {\"key\": None, \"stash\": {}}\n"
        "_CB: dict = {\"key\": None, \"stash\": {}}  # dsv41-opt1: per-slice candidate_blocks stash (fixes Xid 31)\n",
    ),
    (
        "def _min_rows() -> int:\n"
        "    return int(os.environ.get(\"DSV41_SPLIT_MIN_ROWS\", \"1024\"))\n",
        "def _min_rows() -> int:\n"
        "    return int(os.environ.get(\"DSV41_SPLIT_MIN_ROWS\", \"256\"))\n",
    ),
    (
        "def cuts_for(T):\n"
        "    \"\"\"Slice boundaries [0, ..., T] of a T-row split step.\"\"\"\n"
        "    spec = os.environ.get(\"DSV41_SPLIT_CUTS\", \"1024\")\n"
        "    if spec and spec != \"even\":\n"
        "        # row boundaries for a 2,048-row step (scaled to T), each a multiple of DSV41_SPLIT_ALIGN (default 128)\n"
        "        al = int(os.environ.get(\"DSV41_SPLIT_ALIGN\", \"128\"))\n"
        "        cuts = [0] + [min(T - al, max(al, (T * int(c) // 2048) // al * al)) for c in spec.split(\",\")] + [T]\n"
        "    else:\n"
        "        k = max(2, int(os.environ.get(\"DSV41_SPLIT_SLICES\", \"3\")))\n"
        "        k = min(k, T // ALIGN)\n"
        "        cuts = [0] + [max(ALIGN, (T * i // k) // ALIGN * ALIGN) for i in range(1, k)] + [T]\n"
        "    return sorted(set(cuts))\n",
        "def _has_attn_slices_mod() -> bool:\n"
        "    import sys\n"
        "    return sys.modules.get(\"dsv41_attn_slices\") is not None and os.environ.get(\"DSV41_ATTN_SLICES\", \"1\") == \"1\"\n"
        "\n"
        "\n"
        "def cuts_for(T):\n"
        "    \"\"\"Slice boundaries [0, ..., T] of a T-row split step (dsv41-opt1).\"\"\"\n"
        "    al = int(os.environ.get(\"DSV41_SPLIT_ALIGN\", \"128\"))\n"
        "    if T < 1024:\n"
        "        # Contended fair-scheduler slices (e.g. 262 rows): 2 balanced slices >= 128 rows so both hit TC MoE (>=65).\n"
        "        mid = max(al, min(T - al, (T // 2) // al * al))\n"
        "        return sorted(set([0, mid, T]))\n"
        "    spec = os.environ.get(\"DSV41_SPLIT_CUTS\", \"\")\n"
        "    if not spec:\n"
        "        spec = \"1024\" if _has_attn_slices_mod() else (\"512,1536\" if T >= 1536 else \"1024\")\n"
        "    if spec != \"even\":\n"
        "        cuts = [0] + [min(T - al, max(al, (T * int(c) // 2048) // al * al)) for c in spec.split(\",\")] + [T]\n"
        "    else:\n"
        "        k = max(2, int(os.environ.get(\"DSV41_SPLIT_SLICES\", \"3\")))\n"
        "        k = min(k, T // ALIGN)\n"
        "        cuts = [0] + [max(ALIGN, (T * i // k) // ALIGN * ALIGN) for i in range(1, k)] + [T]\n"
        "    return sorted(set(cuts))\n",
    ),
    (
        "            tkb = attn.topk_indices_buffer\n"
        "            has_idx = getattr(attn, \"indexer\", None) is not None\n"
        "            if _TK[\"key\"] is not metas:          # a new step: no slice indices yet\n"
        "                _TK[\"key\"], _TK[\"stash\"] = metas, {}\n"
        "            for i, s in enumerate(sl):\n"
        "                n_i = s.stop - s.start\n"
        "                # Indexer-less layers reuse the top-k rows the last indexer published into the shared buffer. Run\n"
        "                # per slice, the buffer holds the last slice's rows: put back this slice's rows first.\n"
        "                if tkb is not None and not has_idx and i in _TK[\"stash\"]:\n"
        "                    tkb[:n_i].copy_(_TK[\"stash\"][i])\n"
        "                fc.attn_metadata = metas[i]\n"
        "                try:\n"
        "                    o_s = attn(positions[s], x[s], None)\n"
        "                finally:\n"
        "                    fc.attn_metadata = full\n"
        "                if tkb is not None and has_idx:\n"
        "                    _TK[\"stash\"][i] = tkb[:n_i].clone()\n",
        "            tkb = attn.topk_indices_buffer\n"
        "            idx_mod = getattr(attn, \"indexer\", None)\n"
        "            has_idx = idx_mod is not None\n"
        "            iop = getattr(idx_mod, \"indexer_op\", None) if has_idx else None\n"
        "            cbb = getattr(iop, \"candidate_blocks\", None) if iop is not None else None\n"
        "            cwrite = bool(getattr(iop, \"candidate_write\", False)) if iop is not None else False\n"
        "            if _TK[\"key\"] is not metas:          # a new step: no slice indices yet\n"
        "                _TK[\"key\"], _TK[\"stash\"] = metas, {}\n"
        "            if _CB[\"key\"] is not metas:\n"
        "                _CB[\"key\"], _CB[\"stash\"] = metas, {}\n"
        "            for i, s in enumerate(sl):\n"
        "                n_i = s.stop - s.start\n"
        "                if tkb is not None and not has_idx and i in _TK[\"stash\"]:\n"
        "                    tkb[:n_i].copy_(_TK[\"stash\"][i])\n"
        "                if cbb is not None and not cwrite and i in _CB[\"stash\"]:\n"
        "                    cbb[:n_i].copy_(_CB[\"stash\"][i])\n"
        "                fc.attn_metadata = metas[i]\n"
        "                try:\n"
        "                    o_s = attn(positions[s], x[s], None)\n"
        "                finally:\n"
        "                    fc.attn_metadata = full\n"
        "                if tkb is not None and has_idx:\n"
        "                    _TK[\"stash\"][i] = tkb[:n_i].clone()\n"
        "                if cbb is not None and cwrite:\n"
        "                    _CB[\"stash\"][i] = cbb[:n_i].clone()\n",
    ),
    (
        "    tkb = attn.topk_indices_buffer\n"
        "    has_idx = getattr(attn, \"indexer\", None) is not None\n"
        "    if _TK[\"key\"] is not metas:\n"
        "        _TK[\"key\"], _TK[\"stash\"] = metas, {}\n",
        "    tkb = attn.topk_indices_buffer\n"
        "    idx_mod = getattr(attn, \"indexer\", None)\n"
        "    has_idx = idx_mod is not None\n"
        "    iop = getattr(idx_mod, \"indexer_op\", None) if has_idx else None\n"
        "    cbb = getattr(iop, \"candidate_blocks\", None) if iop is not None else None\n"
        "    cwrite = bool(getattr(iop, \"candidate_write\", False)) if iop is not None else False\n"
        "    if _TK[\"key\"] is not metas:\n"
        "        _TK[\"key\"], _TK[\"stash\"] = metas, {}\n"
        "    if _CB[\"key\"] is not metas:\n"
        "        _CB[\"key\"], _CB[\"stash\"] = metas, {}\n",
    ),
    (
        "            if tkb is not None and not has_idx and i in _TK[\"stash\"]:\n"
        "                tkb[:n_i].copy_(_TK[\"stash\"][i])\n"
        "            fc.attn_metadata = metas[i]\n"
        "            try:\n"
        "                o_s = attn(positions[s], xa, None)\n"
        "            finally:\n"
        "                fc.attn_metadata = full\n"
        "            if tkb is not None and has_idx:\n"
        "                _TK[\"stash\"][i] = tkb[:n_i].clone()\n",
        "            if tkb is not None and not has_idx and i in _TK[\"stash\"]:\n"
        "                tkb[:n_i].copy_(_TK[\"stash\"][i])\n"
        "            if cbb is not None and not cwrite and i in _CB[\"stash\"]:\n"
        "                cbb[:n_i].copy_(_CB[\"stash\"][i])\n"
        "            fc.attn_metadata = metas[i]\n"
        "            try:\n"
        "                o_s = attn(positions[s], xa, None)\n"
        "            finally:\n"
        "                fc.attn_metadata = full\n"
        "            if tkb is not None and has_idx:\n"
        "                _TK[\"stash\"][i] = tkb[:n_i].clone()\n"
        "            if cbb is not None and cwrite:\n"
        "                _CB[\"stash\"][i] = cbb[:n_i].clone()\n",
    ),
])

# ---------------------------------------------------------------------------
# 1b. dsv41_attn_slices.py (pure-prefill guard so mixed decode+prefill stays unsliced)
# ---------------------------------------------------------------------------
as_path = SP / "vllm/dsv41_variants_d/dsv41_attn_slices.py"
apply_edits(as_path, [
    (
        "        qsl = self.query_start_loc.np[: R + 1]\n"
        "        slices = []\n",
        "        qsl = self.query_start_loc.np[: R + 1]\n"
        "        # dsv41-opt1: keep mixed decode+prefill steps unsliced (defense-in-depth against decode top-k width)\n"
        "        if os.environ.get(\"DSV41_ATTN_SLICES_PURE_PREFILL\", \"1\") == \"1\":\n"
        "            if R > 1 and int(np.min(np.diff(qsl))) <= 6:\n"
        "                STATS[\"skipped_mixed\"] = STATS.get(\"skipped_mixed\", 0) + 1\n"
        "                return out\n"
        "        slices = []\n",
    ),
])

# ---------------------------------------------------------------------------
# 2. dsv41_ce_ring.py (close 25..1023 row dead zone + catch embed_tokens AR)
# ---------------------------------------------------------------------------
ce_path = SP / "vllm/dsv41_variants_d/dsv41_ce_ring.py"
CE_MED_CODE = '''
# dsv41-opt1: route eager medium/large TP3 all-reduces (>=25 rows, above FlashInfer IPC cap) through CE3
# instead of falling back to unoverlapped NCCL over the Gen3 x4 link.
_IN_CE_CHECK = [False]
_CE_MED_STATS = {"calls": 0, "bypass_pend": 0}


def _ce_med_enabled() -> bool:
    return (_os3.environ.get("DSV41_CE_MEDIUM", "1") == "1"
            and _os3.environ.get("DSV41_CE3", "0") == "1"
            and _os3.environ.get("DSV41_PREFILL_CE", "1") == "1")


def _ce_med_min_bytes() -> int:
    return int(_os3.environ.get("DSV41_CE_MEDIUM_MIN_BYTES", str(25 * 5120 * 2)))


def _ce_med_can_use(comm, t: torch.Tensor) -> bool:
    if not _ce_med_enabled() or _IN_CE_CHECK[0] or comm.world_size != 3:
        return False
    r = _RING[0]
    if r is None:
        return False
    nbytes = t.numel() * t.element_size()
    if nbytes < _ce_med_min_bytes():
        return False
    if not r.takes(t):
        return False
    import sys as _sys
    sr = _sys.modules.get("dsv41_split_reduce")
    if sr is not None and getattr(sr, "_PEND", None):
        _CE_MED_STATS["bypass_pend"] += 1
        return False
    from vllm.distributed.parallel_state import get_tp_group as _gtp
    if comm is not _gtp().device_communicator:
        return False
    return True


from vllm.distributed.device_communicators.cuda_communicator import CudaCommunicator as _CC  # noqa: E402
_ORIG_CC_AR = _CC.__dict__.get("_dsv41_ce_orig_ar") or _CC.all_reduce
_CC._dsv41_ce_orig_ar = _ORIG_CC_AR


def _cc_all_reduce(self, input_: torch.Tensor) -> torch.Tensor:
    if _ce_med_can_use(self, input_):
        _CE_MED_STATS["calls"] += 1
        return _RING[0].all_reduce_owner(input_)
    return _ORIG_CC_AR(self, input_)


_ORIG_STARTUP_CHECK = _startup_check


def _startup_check_guarded() -> None:
    _IN_CE_CHECK[0] = True
    try:
        _ORIG_STARTUP_CHECK()
    finally:
        _IN_CE_CHECK[0] = False


_startup_check = _startup_check_guarded
'''
apply_edits(ce_path, [
    (
        "SETATTR: list = []\n",
        CE_MED_CODE + "\n"
        "SETATTR: list = [{\"target\": \"vllm.distributed.device_communicators.cuda_communicator.CudaCommunicator.all_reduce\",\n"
        "                  \"source\": \"dsv41_ce_ring._cc_all_reduce\"}]\n",
    ),
])

# ---------------------------------------------------------------------------
# 3. dsv41_fair.py (separate solo vs. contended prefill_per_token EWMA)
# ---------------------------------------------------------------------------
fair_path = SP / "vllm/v1/core/sched/dsv41_fair.py"
apply_edits(fair_path, [
    (
        "        # Conservative initial estimate from brief's 1.2-1.5 s / 2048 rows.\n"
        "        self.prefill_per_token = 0.00075\n",
        "        # dsv41-opt1: separate solo (2048-row) vs contended (small-slice) prefill cost EWMAs.\n"
        "        self.prefill_per_token = 0.00075\n"
        "        self.prefill_per_token_solo = 0.00056\n",
    ),
    (
        "        predicted = base + prefill * self.prefill_per_token\n",
        "        ppt = self.prefill_per_token if turn.active else self.prefill_per_token_solo\n"
        "        predicted = base + prefill * ppt\n",
    ),
    (
        "        if p.prefill_tokens:\n"
        "            base = self.decode_cost.get(p.decoders, self.decode_cost[4])\n"
        "            sample = max(0.000001, (elapsed - base) / p.prefill_tokens)\n"
        "            self.prefill_per_token = 0.8 * self.prefill_per_token + 0.2 * sample\n",
        "        if p.prefill_tokens:\n"
        "            base = self.decode_cost.get(p.decoders, self.decode_cost[4])\n"
        "            sample = max(0.000001, (elapsed - base) / p.prefill_tokens)\n"
        "            if p.active:\n"
        "                self.prefill_per_token = 0.8 * self.prefill_per_token + 0.2 * sample\n"
        "            else:\n"
        "                self.prefill_per_token_solo = 0.8 * self.prefill_per_token_solo + 0.2 * sample\n",
    ),
])

# ---------------------------------------------------------------------------
# 4. /opt/dsv41-tc-moe/exl3_tc_hook.py (reclaim 228..264 MiB/card dead 640 ws)
# ---------------------------------------------------------------------------
apply_edits(TC_HOOK, [
    (
        "        if workspace is None:\n"
        "            n_v2 = int(ops.moe_workspace_size_v2(64, _HIDDEN, 640, _TOPK, _EXPERTS))\n"
        "            n_pre = int(ops.moe_workspace_size_prefill(\n"
        "                _TC_PREFILL_ROWS, _HIDDEN, 640, _TOPK, _EXPERTS\n"
        "            ))\n"
        "            if intermediate == 768:  # dsv41 TP3: size for 768 with the try libraries that run it\n"
        "                torch.ops.load_library(\"/opt/dsv41-tc-moe/_dsv41_mm_v2try.abi3.so\")\n"
        "                torch.ops.load_library(\"/opt/dsv41-tc-moe/_dsv41_mm_try.abi3.so\")\n"
        "                n_v2 = max(n_v2, int(torch.ops._dsv41_mm_v2try.moe_workspace_size_v2_try(\n"
        "                    64, _HIDDEN, 768, _TOPK, _EXPERTS)))\n"
        "                n_pre = max(n_pre, int(torch.ops._dsv41_mm_try.moe_workspace_size_prefill_try(\n"
        "                    _TC_PREFILL_ROWS, _HIDDEN, 768, _TOPK, _EXPERTS)))\n"
        "            workspace = torch.empty(max(n_v2, n_pre), dtype=torch.float32, device=device)\n",
        "        if workspace is None:\n"
        "            if intermediate == 768:  # dsv41-opt1: size strictly for 768 try kernels (avoids 540.4 MiB dead 640 ws)\n"
        "                n_v2 = 0\n"
        "                n_pre = 0\n"
        "                if _TC_V2:\n"
        "                    torch.ops.load_library(\"/opt/dsv41-tc-moe/_dsv41_mm_v2try.abi3.so\")\n"
        "                    n_v2 = int(torch.ops._dsv41_mm_v2try.moe_workspace_size_v2_try(\n"
        "                        64, _HIDDEN, 768, _TOPK, _EXPERTS))\n"
        "                if _TC_PREFILL:\n"
        "                    torch.ops.load_library(\"/opt/dsv41-tc-moe/_dsv41_mm_try.abi3.so\")\n"
        "                    n_pre = int(torch.ops._dsv41_mm_try.moe_workspace_size_prefill_try(\n"
        "                        _TC_PREFILL_ROWS, _HIDDEN, 768, _TOPK, _EXPERTS))\n"
        "            else:\n"
        "                n_v2 = int(ops.moe_workspace_size_v2(64, _HIDDEN, 640, _TOPK, _EXPERTS))\n"
        "                n_pre = int(ops.moe_workspace_size_prefill(\n"
        "                    _TC_PREFILL_ROWS, _HIDDEN, 640, _TOPK, _EXPERTS\n"
        "                ))\n"
        "            workspace = torch.empty(max(n_v2, n_pre, 1), dtype=torch.float32, device=device)\n",
    ),
])

# ---------------------------------------------------------------------------
# 5a. dsv41_topk_meta.py (MAX_T 16 -> 24 for 3-4 users)
# ---------------------------------------------------------------------------
tk_path = SP / "vllm/dsv41_variants_d/dsv41_topk_meta.py"
apply_edits(tk_path, [
    (
        "MAX_T = int(os.environ.get(\"DSV41_TOPK_META_MAX\", \"16\"))\n",
        "MAX_T = int(os.environ.get(\"DSV41_TOPK_META_MAX\", \"24\"))  # dsv41-opt1: cover 3-4 users (18/24 rows)\n",
    ),
    (
        "(16, 512, 256, 3), (5, 100, 16, 1)]:\n",
        "(16, 512, 256, 3), (24, 512, 64, 4), (5, 100, 16, 1)]:\n",
    ),
])

# ---------------------------------------------------------------------------
# 5b. hybrid/dsv41_fp8_gemv.py + hybrid/dspark_proposer.py (4-user 20-row draft head!)
# ---------------------------------------------------------------------------
gemv_path = SP / "hybrid/dsv41_fp8_gemv.py"
apply_edits(gemv_path, [
    (
        "MAX_M = 16\n",
        "MAX_M = 32  # dsv41-opt1: cover 4-user draft head (20 rows) with BM=32\n",
    ),
    (
        "        K // SPLIT, BM=16, BN=BN, BK=BK, SPLIT=SPLIT, EVEN_N=N % BN == 0, num_warps=warps, num_stages=stages)\n",
        "        K // SPLIT, BM=16 if M <= 16 else 32, BN=BN, BK=BK, SPLIT=SPLIT, EVEN_N=N % BN == 0, num_warps=warps, num_stages=stages)\n",
    ),
])

dp_path = SP / "hybrid/dspark_proposer.py"
apply_edits(dp_path, [
    (
        "q8 = self._dsv41_draft_head_fp8(head) if (_DSV41_DRAFT_HEAD_FP8 and xh.dim() == 2 and xh.shape[0] <= 16) else None\n",
        "q8 = self._dsv41_draft_head_fp8(head) if (_DSV41_DRAFT_HEAD_FP8 and xh.dim() == 2 and xh.shape[0] <= 32) else None  # dsv41-opt1\n",
    ),
])

# ---------------------------------------------------------------------------
# 5c. ampere/dsv41_wo_a.py + ampere/ampere_sparse.py (3-4 user FP8 wo_a + TP3 G=3 cfg)
# ---------------------------------------------------------------------------
woa_path = SP / "vllm/models/deepseek_v4_1/ampere/dsv41_wo_a.py"
apply_edits(woa_path, [
    (
        "MAX_M = 16\n",
        "MAX_M = 32  # dsv41-opt1: cover 3-4 users (18/24 rows) with BM=32\n",
    ),
    (
        "_wo_a_kernel[(G * R // BN, SPLIT)](x, w_u8, scale, out, part, M, G, R, D, D // SPLIT, BM=16, BN=BN, SPLIT=SPLIT, BK=BK,\n",
        "_wo_a_kernel[(G * R // BN, SPLIT)](x, w_u8, scale, out, part, M, G, R, D, D // SPLIT, BM=16 if M <= 16 else 32, BN=BN, SPLIT=SPLIT, BK=BK,\n",
    ),
    (
        "_WO_A_CFG = {(2, 1024, 4096): (8, 1, 3)}   # (G, R, D) -> (warps per tile, tiles per block, depth), M=6 on CMP 170HX\n",
        "_WO_A_CFG = {(2, 1024, 4096): (8, 1, 3), (3, 1024, 4096): (8, 1, 3)}  # dsv41-opt1: +TP3 G=3\n",
    ),
])

asp_path = SP / "vllm/models/deepseek_v4_1/ampere/ampere_sparse.py"
apply_edits(asp_path, [
    (
        "if _DSV41_WO_A_FP8 and (o.shape[0] <= 16 or __import__('os').environ.get('DSV41_WO_A_ALL', '0') == '1'):\n",
        "if _DSV41_WO_A_FP8 and (o.shape[0] <= int(_dsv41_wos.environ.get('DSV41_WO_A_MAX_M', '24')) or _dsv41_wos.environ.get('DSV41_WO_A_ALL', '0') == '1'):  # dsv41-opt1\n",
    ),
])

# ---------------------------------------------------------------------------
# 5d. mxfp8/dsv41_fp8w.py (configurable DUAL_BYTES -> frees ~150 MiB/card on shared_down)
# ---------------------------------------------------------------------------
fp8w_path = SP / "vllm/model_executor/kernels/linear/mxfp8/dsv41_fp8w.py"
apply_edits(fp8w_path, [
    (
        "DUAL_BYTES = 4 << 20\n",
        "DUAL_BYTES = int(os.environ.get(\"DSV41_FP8W_DUAL_BYTES\", str(2 << 20)))  # dsv41-opt1: free Marlin dup on shared_down (3.75 MiB x 40)\n",
    ),
])

if FAILS:
    print("FAIL:\n" + "\n".join("  " + f for f in FAILS))
    sys.exit(1)
print("opt1 patch", "check OK" if CHECK else "applied cleanly")
