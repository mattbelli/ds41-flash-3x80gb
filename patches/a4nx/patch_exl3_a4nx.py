#!/usr/bin/env python3
"""patch_exl3_a4nx.py [--check] <site-packages>/vllm_exl3/exl3.py - A4NX routed experts in our engine (task 4).

Exact-text edits; each anchor must occur exactly once, else nothing is written.
  1. suffix "a4nx" is an EXL3 name; per-layer marker parameters w13_a4nx / w2_a4nx (like w13_mul1 / w2_mul1)
  2. the marker loader counts marker loads per layer in Python (works on meta tensors in the CPU construction test)
     and checks the A4NX marker value (0x83DCD12D, his q4n_codec.marker)
  3. process_weights_after_loading: a layer is A4NX when every local expert tensor (3 x 384) carried "a4nx" and none
     carried mcg / mul1 (a partial or mixed layer is an error); A4NX layers skip the mcg / mul1 checks, build plain
     inner records (trellis / suh / svh, no LinearEXL3), hand them to /opt/a4nx-ds41/a4nx_hook.py and return before
     any cooperative / fused / mul1 tensor-core state is built
  4. apply_exl3_experts and apply_exl3_fused_moe: an A4NX layer goes to the hook for every row count; an A4NX layer
     without built state raises (never falls back to a path that would decode its bits with the mul1 codebook)
  5. (task 6) MXFP4 source layers: marlin_moe.moe_align_block_size is wrapped by /opt/a4nx-ds41/det_align.py, which
     calls vLLM's own op unless DSV41_DET_ALIGN=1 or /tmp/dsv41_det_align exists (then a deterministic token sort)
Everything else (mul1 layers, the MXFP4 layers' kernels, shared experts, attention) is untouched."""
import sys

MARK = "[a4nx-ds41]"
args = [a for a in sys.argv[1:] if a != "--check"]
CHECK = "--check" in sys.argv[1:]
P = args[0]

HELPERS = '''


# [a4nx-ds41] A4NX routed experts (patch_exl3_a4nx.py): marker accounting, plain inner records, the hook
_A4NX_MARKER = -2082680531
_A4NX_HOOK = None


def _a4nx_hook():
    global _A4NX_HOOK
    if _A4NX_HOOK is None:
        import importlib.util as _ilu
        path = os.environ.get("A4NX_HOOK", "/opt/a4nx-ds41/a4nx_hook.py")
        spec = _ilu.spec_from_file_location("a4nx_hook", path)
        mod = _ilu.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _A4NX_HOOK = mod
    return _A4NX_HOOK


def _a4nx_layer_kind(layer) -> bool:
    """True for an A4NX layer: every local expert tensor carried the a4nx marker and none mcg / mul1."""
    c = getattr(layer, "_a4nx_marker_loads", None) or {}
    n_a4 = int(c.get("a4nx", 0))
    if n_a4 == 0:
        return False
    n_exp = int(len(layer.gate_trellis))
    if n_a4 != 3 * n_exp or c.get("mcg") or c.get("mul1"):
        raise RuntimeError(
            f"A4NX {getattr(layer, 'layer_name', '?')}: {n_a4} a4nx markers for {n_exp} local experts "
            f"(need {3 * n_exp}), mcg {c.get('mcg', 0)}, mul1 {c.get('mul1', 0)}: a layer is all A4NX or none"
        )
    return True


class _A4nxInner:
    """trellis / suh / svh of one A4NX expert projection (already TP-sliced); no LinearEXL3, no codebook flags."""
    __slots__ = ("trellis", "suh", "svh", "mcg", "mul1")

    def __init__(self, trellis, suh, svh, mcg=None, mul1=None):
        self.trellis, self.suh, self.svh = trellis.contiguous(), suh.contiguous(), svh.contiguous()
        self.mcg = self.mul1 = None


def _a4nx_mk(layer):
    return _A4nxInner if getattr(layer, "_a4nx_layer", False) else make_linear_exl3


def _a4nx_det_align_install():
    """Task 6 (det_align.py): wrap marlin_moe.moe_align_block_size; vLLM's own op unless DSV41_DET_ALIGN=1 or
    /tmp/dsv41_det_align exists. Installed when the first MXFP4 source layer is built."""
    import importlib.util as _ilu
    import sys as _sys
    mod = _sys.modules.get("dsv41_det_align")
    if mod is None:
        path = os.environ.get("DSV41_DET_ALIGN_PY", "/opt/a4nx-ds41/det_align.py")
        spec = _ilu.spec_from_file_location("dsv41_det_align", path)
        mod = _ilu.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _sys.modules["dsv41_det_align"] = mod
    mod.install()
    return mod
'''

EDITS = [
    ('EXL3_SUFFIXES = ("trellis", "suh", "svh", "mcg", "mul1")\n',
     'EXL3_SUFFIXES = ("trellis", "suh", "svh", "mcg", "mul1", "a4nx")  # [a4nx-ds41] + a4nx\n'),
    ('''        w2_mul1 = Parameter(
            torch.zeros(num_experts, 1, dtype=torch.int32),
            requires_grad=False,
        )
''', '''        w2_mul1 = Parameter(
            torch.zeros(num_experts, 1, dtype=torch.int32),
            requires_grad=False,
        )
        # [a4nx-ds41] A4NX codebook markers (same shapes as the mul1 markers)
        w13_a4nx = Parameter(torch.zeros(num_experts, 2, 1, dtype=torch.int32), requires_grad=False)
        w2_a4nx = Parameter(torch.zeros(num_experts, 1, dtype=torch.int32), requires_grad=False)
'''),
    ('''            "w2_mul1": w2_mul1,
        }
''', '''            "w2_mul1": w2_mul1,
            "w13_a4nx": w13_a4nx,  # [a4nx-ds41]
            "w2_a4nx": w2_a4nx,
        }
'''),
    ('''        if suffix in ("mcg", "mul1"):
            # Codebook markers are scalars ([] or [1]); keep the value per expert
            # tensor so process_weights_after_loading can pick the codebook.
            if owner_mod is None:
                raise RuntimeError("EXL3 marker load missing owner module")
''', '''        if suffix in ("mcg", "mul1", "a4nx"):  # [a4nx-ds41] + a4nx
            # Codebook markers are scalars ([] or [1]); keep the value per expert
            # tensor so process_weights_after_loading can pick the codebook.
            if owner_mod is None:
                raise RuntimeError("EXL3 marker load missing owner module")
            _a4c = owner_mod.__dict__.setdefault("_a4nx_marker_loads", {})  # [a4nx-ds41] Python count, meta-safe
            _a4c[suffix] = _a4c.get(suffix, 0) + 1
            if suffix == "a4nx" and loaded.numel() and int(loaded.reshape(-1)[0].item()) != _A4NX_MARKER:
                raise RuntimeError(f"A4NX marker value {int(loaded.reshape(-1)[0].item())} != {_A4NX_MARKER}")
'''),
    ('''            "w2_mcg",
            "w2_mul1",
        ):
            if hasattr(layer, name):
''', '''            "w2_mcg",
            "w2_mul1",
            "w13_a4nx",  # [a4nx-ds41]
            "w2_a4nx",
        ):
            if hasattr(layer, name):
'''),
    ('''        _check_moe_codebook_markers(layer.w13_mcg, layer.w13_mul1, "w13")
        _check_moe_codebook_markers(layer.w2_mcg, layer.w2_mul1, "w2")
''', '''        layer._a4nx_layer = _a4nx_layer_kind(layer)  # [a4nx-ds41]
        if not layer._a4nx_layer:
            _check_moe_codebook_markers(layer.w13_mcg, layer.w13_mul1, "w13")
            _check_moe_codebook_markers(layer.w2_mcg, layer.w2_mul1, "w2")
            for _pl in (layer.gate_trellis, layer.up_trellis, layer.down_trellis):  # [a4nx-ds41] the load check now
                for _t in _pl:                                                    # takes 8-word steps (A4NX 2.5):
                    if int(_t.shape[-1]) % 16:                                    # every other layer keeps 16
                        raise RuntimeError(f"EXL3 trellis K_words not multiple of 16: {tuple(_t.shape)} "
                                           "(only A4NX layers take half-bit rates)")
'''),
    ('''            if int(sharded.shape[-1]) % 16 != 0:
                raise RuntimeError(
                    f"EXL3 trellis K_words not multiple of 16: {tuple(sharded.shape)}"
''', '''            if int(sharded.shape[-1]) % 8 != 0:  # [a4nx-ds41] A4NX 2.5 = 40 words; non-A4NX re-checked for 16 later
                raise RuntimeError(
                    f"EXL3 trellis K_words not multiple of 8: {tuple(sharded.shape)}"
'''),
    ('''                        or shape[-1] % 16 or not 2 <= shape[-1] // 16 <= 8
''', '''                        or shape[-1] % 8 or not 32 <= shape[-1] <= 128  # [a4nx-ds41] A4NX 2.5: 40 words
'''),
    ('''            gate = make_linear_exl3(
                gt,''', '''            gate = _a4nx_mk(layer)(  # [a4nx-ds41]
                gt,'''),
    ('''            up = make_linear_exl3(
                ut,''', '''            up = _a4nx_mk(layer)(  # [a4nx-ds41]
                ut,'''),
    ('''            down = make_linear_exl3(
                dt,''', '''            down = _a4nx_mk(layer)(  # [a4nx-ds41]
                dt,'''),
    ('''        fused_ok = False
        fused_err = None
        # Fused/native MoE launches take a single K for gate/up/down across the
''', '''        if layer._a4nx_layer:  # [a4nx-ds41] A4NX: its own tables and kernels; no coop / fused / mul1 TC state
            layer._exl3_ptrs = None
            layer._exl3_tc = None
            _a4nx_hook().build(layer, inners)
            gc.collect()
            return
        fused_ok = False
        fused_err = None
        # Fused/native MoE launches take a single K for gate/up/down across the
'''),
    ('''    """Shipped routed-expert apply. `fused=None` honors EXL3_FUSED_MOE."""
''', '''    """Shipped routed-expert apply. `fused=None` honors EXL3_FUSED_MOE."""
    if getattr(layer, "_a4nx_layer", False):  # [a4nx-ds41] every row count; never another path
        return _a4nx_hook().apply(x, topk_ids, topk_weights, layer, limit)
'''),
    ('''    """One exl3_moe launch per layer, with fat-expert fallback. Supports mixed-K via exl3_moe_mixedk."""
''', '''    """One exl3_moe launch per layer, with fat-expert fallback. Supports mixed-K via exl3_moe_mixedk."""
    if getattr(layer, "_a4nx_layer", False):  # [a4nx-ds41]
        return _a4nx_hook().apply(x2d, ids, weights, layer, limit)
'''),
    ('''            if _exl3_is_source_layer(self, prefix):  # [ds41-custom-pack source layers]
''', '''            if _exl3_is_source_layer(self, prefix):  # [ds41-custom-pack source layers]
                _a4nx_det_align_install()  # [a4nx-ds41] task 6: deterministic Marlin token sort, off unless switched
'''),
]

s = open(P).read()
if MARK in s:
    print("already patched", P); sys.exit(0)
bad = [i for i, (o, _) in enumerate(EDITS) if s.count(o) != 1]
if bad:
    print("anchors not found exactly once:", bad, [s.count(EDITS[i][0]) for i in bad]); sys.exit(1)
if CHECK:
    print("check ok:", P); sys.exit(0)
for o, n in EDITS:
    s = s.replace(o, n)
s = s.rstrip("\n") + HELPERS
open(P, "w").write(s)
print("patched", P, f"({len(EDITS)} edits + helpers)")
