#!/usr/bin/env python3
"""ds41-custom-pack: per-projection expert widths in vllm-exl3 (gate/up and down at different integer K per layer).

The cooperative decode kernel (exl3_moe_coop) and the generic exl3_moe kernel already take separate K for gate, up
and down; the plugin passed one K three times and counted a layer with gate/up != down as "mixed-K", which drops it
to the eager reference path. This patch:
  1. `layer_bits` entries may be an integer (as before) or {"gate_up": K, "down": K}, K an integer 2-6.
  2. The mixed-K decision is made per projection group: a layer is mixed only if gate/up widths differ across
     experts (or gate != up) or down widths differ across experts. gate/up uniform + down uniform keeps the fused
     paths. The checkpoint's trellis shapes are checked against the declared widths (load fails loudly on mismatch).
  3. The kernel calls pass (K_gu, K_gu, K_d) instead of (K, K, K); the native fat down GEMM (mcg-only, unused by
     mul1 packs) is skipped when down's K differs from gate's.
With uniform K everywhere every value is what it was before, so stock packs behave exactly as before.
  4. physical_k_compat.py (wraps the fused-state builder and demanded ONE physical K over gate/up/down) accepts
     gate/up uniform + down uniform and records the down K as layer._exl3_k_d.
  5. k78_compat.py (wraps Exl3Config.__init__ and int()-casts every layer_bits value) passes dict entries through
     to the parser in (1), which validates them strictly.
Applies on top of the image's installed plugin (after the recipe's vllm-exl3 patches).
usage: patch_exl3_proj_bits.py [--check] <site-packages>/vllm_exl3"""
import sys

MARK = "ds41-custom-pack proj bits"
args = [a for a in sys.argv[1:] if a != "--check"]
CHECK = "--check" in sys.argv[1:]
if len(args) != 1:
    sys.exit(__doc__)
P = args[0]

HELPER = '''

# [ds41-custom-pack proj bits] per-projection-group K split (unit-tested on CPU: patch/test_proj_bits.py)
def _exl3_proj_k_split(k_values, declared=None):
    """k_values: [gate, up, down] K per expert, flattened. Returns (mixed, k_gu, k_d).
    mixed is False when gate == up for every expert, gate/up is one K across experts and down is one K across
    experts; then k_gu / k_d are those K. declared: optional (gu, d) from layer_bits, checked against the shapes."""
    gu = set(k_values[0::3]) | set(k_values[1::3])
    dn = set(k_values[2::3])
    if len(gu) != 1 or len(dn) != 1:
        return True, None, None
    k_gu, k_d = next(iter(gu)), next(iter(dn))
    if declared is not None and tuple(int(x) for x in declared) != (k_gu, k_d):
        raise ValueError(
            f"EXL3 layer_bits declares gate_up/down {tuple(declared)} but the checkpoint trellis has {(k_gu, k_d)}"
        )
    return False, k_gu, k_d


def _exl3_parse_layer_bits(raw):
    """layer_bits values: int K, or {"gate_up": K, "down": K}. Returns (base K per layer, (gu, d) per layer)."""
    base, proj = {}, {}
    for k, v in dict(raw or {}).items():
        if isinstance(v, dict):
            unknown = set(v) - {"gate_up", "down"}
            if unknown or "gate_up" not in v or "down" not in v:
                raise ValueError(f"layer_bits[{k}] must be an int or {{'gate_up': K, 'down': K}}, got {v}")
            gu, d = v["gate_up"], v["down"]
        else:
            gu = d = v
        for name, x in (("gate_up", gu), ("down", d)):
            if isinstance(x, bool) or not isinstance(x, (int, float)) or int(x) != x or int(x) not in (2, 3, 4, 5, 6):
                raise ValueError(f"unsupported EXL3 bits={x} ({name}) for layer {k}")
        base[int(k)] = int(gu)
        proj[int(k)] = (int(gu), int(d))
    return base, proj
'''

PAIRS = [
    # 0. helpers after the MOE_ACT_SILU constant (module level)
    ("MOE_ACT_SILU = 0\n", "MOE_ACT_SILU = 0\n" + HELPER, 1),
    # 1. config parsing
    ("""        self.layer_bits: dict[int, int] = {
            int(k): int(v) for k, v in dict(raw_layer_bits).items()
        }
""", """        self.layer_bits, self.layer_bits_proj = _exl3_parse_layer_bits(raw_layer_bits)  # [ds41-custom-pack proj bits]
""", 1),
    # 2. per-projection lookup next to bits_for_prefix
    ("""    def bits_for_prefix(self, prefix: str) -> int:
""", """    def proj_bits_for_prefix(self, prefix: str):
        \"\"\"[ds41-custom-pack proj bits] (gate_up K, down K) declared for this layer, or None.\"\"\"
        m = self._LAYER_RE.search(prefix or "")
        if m is None:
            return None
        return getattr(self, "layer_bits_proj", {}).get(int(m.group(1)))

    def bits_for_prefix(self, prefix: str) -> int:
""", 1),
    # 3. carry the declared widths to the method
    ("""            return Exl3MoEMethod(
                layer.moe_config, self, bits=self.bits_for_prefix(prefix)
            )
""", """            _m = Exl3MoEMethod(
                layer.moe_config, self, bits=self.bits_for_prefix(prefix)
            )
            _m.proj_bits = self.proj_bits_for_prefix(prefix)  # [ds41-custom-pack proj bits]
            return _m
""", 1),
    # 4. mixed-K per projection group
    ("""        mixed_k = len(set(k_values)) > 1
        layer._exl3_mixed_k = mixed_k
""", """        mixed_k, _k_gu, _k_d = _exl3_proj_k_split(k_values, getattr(self, "proj_bits", None))  # [ds41-custom-pack proj bits]
        layer._exl3_k_gu, layer._exl3_k_d = _k_gu, _k_d
        layer._exl3_mixed_k = mixed_k
""", 1),
    # 5. scalar K for the fused state = gate/up K from the shapes (equal to the config K for uniform packs)
    ("""        layer._exl3_k = int(layer._exl3_bits)
""", """        layer._exl3_k = int(getattr(layer, "_exl3_k_gu", None) or layer._exl3_bits)  # [ds41-custom-pack proj bits]
""", 2),
    # 6. coop calls (decode fast path and the stock coop branch)
    ("""                k, k, k, mcg, mul1, MOE_ACT_SILU,
""", """                k, k, int(getattr(layer, "_exl3_k_d", None) or k), mcg, mul1, MOE_ACT_SILU,  # [ds41-custom-pack proj bits]
""", 2),
    # 7. generic exl3_moe call
    ("""            MOE_ACT_SILU,
            k,
            k,
            k,
""", """            MOE_ACT_SILU,
            k,
            k,
            int(getattr(layer, "_exl3_k_d", None) or k),  # [ds41-custom-pack proj bits]
""", 1),
    # 8. native fat down GEMM uses gate's K: only when down's K matches
    ("""            and k == 4
            and mcg
            and not mul1
            and native_c is not None
            and hasattr(native_c, "exl3_fat_gemm_scatter")
""", """            and k == 4
            and int(getattr(down, "K", k)) == k  # [ds41-custom-pack proj bits]
            and mcg
            and not mul1
            and native_c is not None
            and hasattr(native_c, "exl3_fat_gemm_scatter")
""", 1),
]

PAIRS_PK = [
    ("""        physical = _physical_k_values(inners)
        if len(physical) != 1:
            raise RuntimeError(
                "EXL3 fused MoE requires one physical K across gate/up/down and "
                f"all local experts; loaded K values={sorted(physical)}"
            )
        physical_k = next(iter(physical))
        if not 1 <= physical_k <= 8:
""", """        # [ds41-custom-pack proj bits] one K for gate/up and one for down (the kernels take K_gu and K_d)
        physical = _physical_k_values([{"gate": p["gate"], "up": p["up"], "down": p["gate"]} for p in inners])
        physical_d = _physical_k_values([{"gate": p["down"], "up": p["down"], "down": p["down"]} for p in inners])
        if len(physical) != 1 or len(physical_d) != 1:
            raise RuntimeError(
                "EXL3 fused MoE requires one physical K across gate/up and one across down for "
                f"all local experts; loaded K values gate/up={sorted(physical)} down={sorted(physical_d)}"
            )
        physical_k = next(iter(physical))
        physical_k_d = next(iter(physical_d))
        if not (1 <= physical_k <= 8 and 1 <= physical_k_d <= 8):
""", 1),
    ("""        layer._exl3_k = physical_k
""", """        layer._exl3_k = physical_k
        layer._exl3_k_gu, layer._exl3_k_d = physical_k, physical_k_d  # [ds41-custom-pack proj bits]
""", 1),
]
PAIRS_K78 = [
    ("""            for key, value in original_layer_bits.items():
                k = _validate_k(value, f"layer_bits[{key}]")
""", """            for key, value in original_layer_bits.items():
                if isinstance(value, dict):  # [ds41-custom-pack proj bits] validated by Exl3Config's parser
                    safe_layer_bits[key] = value
                    restored_layer_bits[int(key)] = value.get("gate_up")
                    continue
                k = _validate_k(value, f"layer_bits[{key}]")
""", 1),
    ("""        if original_layer_bits is not None:
            self.layer_bits = restored_layer_bits
""", """        if original_layer_bits is not None:
            self.layer_bits = {k: int(v) for k, v in restored_layer_bits.items()}  # [ds41-custom-pack proj bits]
""", 1),
]
FILES = [("exl3.py", PAIRS), ("physical_k_compat.py", PAIRS_PK), ("k78_compat.py", PAIRS_K78)]
rc = 0
for name, pairs in FILES:
    f = P.rstrip("/") + "/" + name
    s = open(f).read()
    if MARK in s:
        print("already patched", f)
        continue
    bad = [(i, s.count(o), n) for i, (o, _, n) in enumerate(pairs) if s.count(o) != n]
    if bad:
        for i, c, n in bad:
            print(f"{name} anchor {i}: found {c}, expected {n}: {pairs[i][0][:70]!r}")
        rc = 1
        continue
    if CHECK:
        print(f"check ok: all {len(pairs)} anchors match in {f} (not written)")
        continue
    for o, n, c in pairs:
        s = s.replace(o, n)
    open(f, "w").write(s)
    print("patched", f)
sys.exit(rc)
