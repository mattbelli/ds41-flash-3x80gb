#!/usr/bin/env python3
"""ds41-custom-pack: chosen TRUNK layers' routed experts in the original MXFP4 (vLLM's Mxfp4MoEMethod, Marlin W4A16
on sm_80), the rest EXL3. Switchable per layer by config:
    "source_expert_layers": [25, 26]        (in the hybrid's quantization_config; default: none)
Today only layers >= mtp_experts_start_layer (the drafter, 40+) can take the source method. This adds a route by an
explicit list, checked before the drafter rule, that uses the same delegate (`_mtp_expert_method`: Mxfp4Config's MoE
method, which on this image prepares Marlin weights through `hybrid/marlin_staged.py`). A listed layer whose
delegate cannot be built fails the load loudly instead of falling back to EXL3 (it would have no trellis tensors).
The pack must hold those layers as official-format tensors (layers.L.ffn.experts.E.w{1,2,3}.weight I8 +
.scale F8_E8M0); `pipeline/repack_mxfp4.py` writes them from the local Q8 GGUF.
Independent of patch_exl3_proj_bits.py (either order). Applies to the image's installed vllm_exl3/exl3.py.
usage: patch_exl3_source_layers.py [--check] <site-packages>/vllm_exl3/exl3.py"""
import sys

MARK = "ds41-custom-pack source layers"
args = [a for a in sys.argv[1:] if a != "--check"]
CHECK = "--check" in sys.argv[1:]
if len(args) != 1:
    sys.exit(__doc__)
P = args[0]

PAIRS = [
    # 1. keep the key off __init__'s kwargs (it swallows unknown ones) ...
    ("""            "mtp_experts_start_layer",
        }
""", """            "mtp_experts_start_layer",
            "source_expert_layers",  # [ds41-custom-pack source layers]
        }
""", 1),
    # 2. ... and parse it explicitly
    ("""        inst.mtp_experts_start_layer = config.get("mtp_experts_start_layer")
        return inst
""", """        inst.mtp_experts_start_layer = config.get("mtp_experts_start_layer")
        inst.source_expert_layers = _exl3_parse_source_layers(config.get("source_expert_layers"))  # [ds41-custom-pack source layers]
        return inst
""", 1),
    # 3. route listed trunk layers to the source-format delegate
    ("""        if isinstance(layer, RoutedExperts):
            # Draft/MTP blocks construct with plain layers.N prefixes (the
""", """        if isinstance(layer, RoutedExperts):
            if _exl3_is_source_layer(self, prefix):  # [ds41-custom-pack source layers]
                dm, how = self._mtp_expert_method(layer, prefix)
                if dm is None:
                    raise ValueError(
                        f"source_expert_layers lists {prefix} but no source-format MoE method is available ({how})"
                    )
                if os.environ.get("VLLM_EXL3_LOG_MOE_ROUTING"):
                    print(f"[exl3-routing] MoE {prefix} -> source via {how} (source_expert_layers)", flush=True)
                return dm
            # Draft/MTP blocks construct with plain layers.N prefixes (the
""", 1),
    # 4. helpers at module level
    ("MOE_ACT_SILU = 0\n", '''MOE_ACT_SILU = 0


# [ds41-custom-pack source layers] helpers (unit-tested on CPU: patch/test_source_layers.py)
def _exl3_parse_source_layers(raw):
    """None / [] -> empty set; a list of layer indices (ints or digit strings) -> set of ints."""
    if raw is None:
        return frozenset()
    if isinstance(raw, (str, bytes, dict)) or not hasattr(raw, "__iter__"):
        raise ValueError(f"source_expert_layers must be a list of layer indices, got {raw!r}")
    out = set()
    for x in raw:
        if isinstance(x, bool) or not (isinstance(x, int) or (isinstance(x, str) and x.isdigit())):
            raise ValueError(f"source_expert_layers: bad layer index {x!r}")
        out.add(int(x))
    return frozenset(out)


def _exl3_is_source_layer(cfg, prefix):
    src = getattr(cfg, "source_expert_layers", None)
    if not src:
        return False
    m = re.search(r"(?:^|\\.)layers\\.(\\d+)\\.", (prefix or "") + ".")
    return bool(m) and int(m.group(1)) in src
''', 1),
]

s = open(P).read()
if MARK in s:
    print("already patched", P)
    sys.exit(0)
bad = [(i, s.count(o), n) for i, (o, _, n) in enumerate(PAIRS) if s.count(o) != n]
if bad:
    for i, c, n in bad:
        print(f"anchor {i}: found {c}, expected {n}: {PAIRS[i][0][:70]!r}")
    sys.exit(1)
if CHECK:
    print(f"check ok: all {len(PAIRS)} anchors match in {P} (not written)")
    sys.exit(0)
for o, n, c in PAIRS:
    s = s.replace(o, n)
open(P, "w").write(s)
print("patched", P)
