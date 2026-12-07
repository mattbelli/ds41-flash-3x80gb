#!/usr/bin/env python3
"""patch_exl3_fitq.py [--check] <site-packages>/vllm_exl3/exl3.py

Minimal 3-anchor extension on top of [a4nx-ds41] in vllm_exl3/exl3.py so a layer
whose tensors carry the FITQ SyAv marker (0x46495451 = 1179210833) on the "a4nx"
suffix routes through a4nx_hook with codebook=5 alongside A4NX layers (codebook=4).
Mixed A4NX + FITQ within one layer is refused loudly.
"""
from __future__ import annotations

import sys
from pathlib import Path

MARK = "[fitq-pilot]"
EDITS = [
    (
        '''_A4NX_MARKER = -2082680531
_A4NX_HOOK = None''',
        '''_A4NX_MARKER = -2082680531
_FITQ_SYAV_MARKER = 1179210833  # [fitq-pilot] 0x46495451 ("FITQ")
_A4NX_HOOK = None'''
    ),
    (
        '''            if suffix == "a4nx" and loaded.numel() and int(loaded.reshape(-1)[0].item()) != _A4NX_MARKER:
                raise RuntimeError(f"A4NX marker value {int(loaded.reshape(-1)[0].item())} != {_A4NX_MARKER}")''',
        '''            if suffix == "a4nx" and loaded.numel():  # [fitq-pilot] accept A4NX or FITQ SyAv marker
                _mv = int(loaded.reshape(-1)[0].item())
                if _mv == _FITQ_SYAV_MARKER:
                    _a4c["fitq_syav"] = _a4c.get("fitq_syav", 0) + 1
                elif _mv != _A4NX_MARKER:
                    raise RuntimeError(f"A4NX/FITQ marker value {_mv} not in ({_A4NX_MARKER}, {_FITQ_SYAV_MARKER})")'''
    ),
    (
        '''    if n_a4 != 3 * n_exp or c.get("mcg") or c.get("mul1"):
        raise RuntimeError(
            f"A4NX {getattr(layer, 'layer_name', '?')}: {n_a4} a4nx markers for {n_exp} local experts "
            f"(need {3 * n_exp}), mcg {c.get('mcg', 0)}, mul1 {c.get('mul1', 0)}: a layer is all A4NX or none"
        )
    return True''',
        '''    n_fq = int(c.get("fitq_syav", 0))  # [fitq-pilot]
    if n_a4 != 3 * n_exp or c.get("mcg") or c.get("mul1") or (n_fq not in (0, n_a4)):
        raise RuntimeError(
            f"A4NX/FITQ {getattr(layer, 'layer_name', '?')}: {n_a4} markers (fitq={n_fq}) for {n_exp} local experts "
            f"(need {3 * n_exp}), mcg {c.get('mcg', 0)}, mul1 {c.get('mul1', 0)}: a layer must be uniform A4NX or uniform FITQ"
        )
    layer._fitq_syav_layer = (n_fq == n_a4 and n_fq > 0)
    return True'''
    ),
]


def main() -> None:
    args = [a for a in sys.argv[1:] if a != "--check"]
    check = "--check" in sys.argv[1:]
    p = Path(args[0])
    s = p.read_text()
    if MARK in s:
        print("already patched", p)
        return
    bad = [(i, s.count(o)) for i, (o, _) in enumerate(EDITS) if s.count(o) != 1]
    if bad:
        print("anchors not found exactly once:", bad, file=sys.stderr)
        sys.exit(1)
    if check:
        print("check ok:", p)
        return
    for o, n in EDITS:
        s = s.replace(o, n, 1)
    p.write_text(s)
    print(f"patched {p} ({len(EDITS)} edits, {MARK})")


if __name__ == "__main__":
    main()
