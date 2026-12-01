#!/usr/bin/env python3
"""Recalibrate dsv41_dynk.py COSTS[1] for TP3 (measured 2026-11-26):
At R=1 on TP3, fixed:5 beats fixed:3 even on prose (167.0 vs 163.2 tok/s) because dsv41_gate skips
low-confidence MoE rows at k=5 and disables itself at k=3. TP4's COSTS[1]={3: 15.4, 5: 16.6} caused
18-49% premature drops to k=3 on 1-user steps (155.5 vs 167.0 tok/s prose).
Setting COSTS[1][3] = 16.6 keeps R=1 at k=5 while keeping R=2..4 adaptive (551/338/314 tok/s at 4u).
"""
import sys
from pathlib import Path

P = Path(sys.argv[1])
CHECK = "--check" in sys.argv
MARK = "# dsv41-opt2"
s = P.read_text()
if MARK in s:
    print("already patched:", P)
    sys.exit(0)
old = "COSTS = {1: {3: 15.4, 4: 16.6, 5: 16.6}, 2: {3: 21.0, 4: 24.5, 5: 24.8}, 3: {3: 25.4, 4: 30.2, 5: 31.0},\n"
new = (
    "# dsv41-opt2 TP3: k=5 beats k=3 at R=1 (167 vs 163 tok/s prose), keep R=2..4 adaptive\n"
    "COSTS = {1: {3: 16.6, 4: 16.6, 5: 16.6}, 2: {3: 21.0, 4: 24.5, 5: 24.8}, 3: {3: 25.4, 4: 30.2, 5: 31.0},\n"
)
assert s.count(old) == 1, f"anchor matched {s.count(old)}x"
if CHECK:
    print("check OK:", P)
    sys.exit(0)
P.write_text(s.replace(old, new, 1))
print("patched:", P)
