#!/usr/bin/env python3
"""fitq_rank_check.py - Exact 1-card numerical gate of FITQ 1.0 SyAv (Codebook=5) kernels across all 3 TP3 ranks.

Runs inside ds41-cmp170hx:tp3-opt4-fitq1 on ONE card (default GPU 0), before booting vLLM:
  - Loads a real encoded FITQ shard (default L22-fitq-t3.safetensors)
  - Slices via served loader (`vllm_exl3.exl3.shard_exl3_col` / `shard_exl3_row`, aligned=True, TP_ALIGN=128, TP_ROTATE=1)
  - Builds served hook tables (`_a4nx_hook().build()` with `_fitq_syav_layer = True`, asserting key=262 & cb=5)
  - Runs decode (64 rows) and prefill (1024 rows) kernels on real held-out inputs (`X_L22_ho.npy`) + real router
  - Compares every rank (0, 1, 2) and sum(ranks 0+1+2) against exact FP32 normative reconstruction (`reconstruct_fitq_vllm_proj`)
  - Thresholds: rel_err < 0.03 (A4NX_ACT=i8), < 0.01 (A4NX_ACT=fp16), sentinel > 0.5.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import types

import numpy as np
import torch
from safetensors import safe_open

os.environ.setdefault("VLLM_EXL3_MOE_TP_ALIGN", "128")
os.environ.setdefault("VLLM_EXL3_MOE_TP_ROTATE", "1")

PILOT_ROOT = os.environ.get("PILOT_ROOT", "/pilot")
if PILOT_ROOT not in sys.path:
    sys.path.insert(0, PILOT_ROOT)
from encode_fitq_layer import reconstruct_fitq_vllm_proj  # noqa: E402

P1_HYBRID = "/home/mbelli/ds41-custom-pack/models/mx-25-26/DeepSeek-V4.1-Flash-1017-hybrid"
CAP_DIR = "/home/mbelli/a4nx-ds41/capture/runs/20261124T230143-window/cap"
SUBSET = list(range(0, 384, 6))
ROWS = {"decode": 64, "prefill": 1024}
TOL = {"i8": 0.03, "fp16": 0.01}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", required=True, help="FITQ shard path (e.g. /pilot/shards/L22-fitq-t3.safetensors)")
    ap.add_argument("--layer", type=int, default=22)
    ap.add_argument("--code", default="t3", choices=["t2p5", "t3"], help="gate/up (w1/w3) code")
    ap.add_argument("--code-down", default=None, choices=["t2p5", "t3"], help="down (w2) code (default same as --code)")
    ap.add_argument("--out", required=True, help="output dir for result JSON")
    return ap.parse_args()


@torch.no_grad()
def main() -> None:
    A = parse_args()
    t0 = time.time()
    L, LL = A.layer, f"{A.layer:02d}"
    act = os.environ.get("A4NX_ACT", "i8")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    log = lambda *m: print(f"[{time.strftime('%T')} fitq-rc]", *m, flush=True)

    from vllm_exl3 import exl3 as served

    layer_name = f"language_model.model.layers.{L}.ffn.experts"
    rot = served.moe_tp_rotation(types.SimpleNamespace(layer_name=layer_name), 3)

    sf = safe_open(A.shard, "pt")
    meta = sf.metadata() or {}
    assert "FIXTURE" not in meta.get("fitq_syav_ds41", ""), f"refusing fixture shard: {meta}"
    full = {}
    for e in range(384):
        for w in ("w1", "w3", "w2"):
            for s in ("trellis", "suh", "svh"):
                full[(e, w, s)] = sf.get_tensor(f"layers.{L}.ffn.experts.{e}.{w}.{s}")
    log(f"loaded {A.shard} ({len(full)} tensors, {meta.get('fitq_syav_ds41')}); rot={rot}")

    def sliced(e: int, w: str, s: str, rank: int) -> torch.Tensor:
        eff = (rank + rot) % 3
        fn = served.shard_exl3_col if w in ("w1", "w3") else served.shard_exl3_row
        return fn(full[(e, w, s)], s, eff, 3, aligned=True)

    # Real held-out inputs + real router restricted to 64 experts (every 6th)
    X_ho = torch.from_numpy(np.load(f"{CAP_DIR}/X_L{LL}_ho.npy")[: sum(ROWS.values())].astype(np.float32))
    wm = json.load(open(f"{P1_HYBRID}/model.safetensors.index.json"))["weight_map"]
    def p1t(k: str) -> torch.Tensor:
        g = safe_open(os.path.realpath(f"{P1_HYBRID}/{wm[k]}"), "pt")
        return g.get_tensor(k).float()

    Wg, bias = p1t(f"layers.{L}.ffn.gate.weight"), p1t(f"layers.{L}.ffn.gate.bias")
    xb = X_ho.to(torch.bfloat16)
    scores = torch.nn.functional.softplus(xb.float() @ Wg.T).sqrt()
    mask = torch.full((384,), float("-inf"))
    mask[SUBSET] = 0.0
    ids_all = (scores + bias + mask).topk(6, dim=-1)[1]
    w_all = scores.gather(1, ids_all)
    w_all = (w_all / w_all.sum(-1, keepdim=True) * 1.5).float()

    dev = torch.device("cuda", 0)
    log(f"device={torch.cuda.get_device_name(0)}, A4NX_ACT={act}")

    # Cache reconstructed FP32 expert matrices on GPU per rank (only active subset experts)
    def moe_ref(x_f32: torch.Tensor, ids: torch.Tensor, wts: torch.Tensor, rank: int | None = None) -> torch.Tensor:
        y = torch.zeros(x_f32.shape[0], 5120, dtype=torch.float32, device=dev)
        for e in sorted(set(ids.reshape(-1).tolist())):
            sel = ids == e
            rows = sel.any(-1).nonzero().squeeze(-1)
            we = (wts * sel).sum(-1)[rows].view(-1, 1)
            Q = {}
            for w in ("w1", "w3", "w2"):
                tr = (sliced(e, w, "trellis", rank) if rank is not None else full[(e, w, "trellis")])
                su = (sliced(e, w, "suh", rank) if rank is not None else full[(e, w, "suh")])
                sv = (sliced(e, w, "svh", rank) if rank is not None else full[(e, w, "svh")])
                w_code = (A.code_down or A.code) if w == "w2" else A.code
                Q[w] = reconstruct_fitq_vllm_proj(tr, su, sv, w_code, device=dev)
            xe = x_f32[rows]
            g = (xe @ Q["w1"].T).clamp(max=10.0)
            u = (xe @ Q["w3"].T).clamp(-10.0, 10.0)
            y[rows] += we * ((g * torch.sigmoid(g) * u) @ Q["w2"].T)
        return y

    hook = served._a4nx_hook()
    layers = {}
    c_dn = A.code_down or A.code
    expect_key = {("t2p5", "t2p5"): 261, ("t3", "t3"): 262, ("t2p5", "t3"): 357}[(A.code, c_dn)]
    for r in range(3):
        inners = [
            {
                p: types.SimpleNamespace(**{
                    s: sliced(e, w, s, r).to(dev, copy=True).contiguous()
                    for s in ("trellis", "suh", "svh")
                })
                for p, w in (("gate", "w1"), ("up", "w3"), ("down", "w2"))
            }
            for e in range(384)
        ]
        lay = types.SimpleNamespace(
            layer_name=layer_name,
            layer_idx=L,
            _exl3_intermediate_local=768,
            _exl3_hidden_size=5120,
            expert_map=None,
            _fitq_syav_layer=True,
        )
        hook.build(lay, inners)
        st = lay._a4nx
        assert st["key"] == expect_key and st["codebook"] == 5, st
        layers[r] = (lay, inners)
        log(f"rank {r} (slice {(r + rot) % 3}): built key={st['key']} cb={st['codebook']}")

    results = []
    def case(name: str, rel: float, tol: float, cond: str = "<") -> None:
        ok = (rel < tol) if cond == "<" else (rel > tol)
        results.append({"case": name, "rel_err": rel, "tol": tol, "cond": cond, "pass": ok})
        print(f"CASE act={act} {name} rel_err={rel:.5f} ({cond} {tol}) {'PASS' if ok else 'FAIL'}", flush=True)

    off = 0
    for kern in ("decode", "prefill"):
        n = ROWS[kern]
        x = xb[off : off + n].to(dev)
        ids = ids_all[off : off + n].to(dev)
        w = w_all[off : off + n].to(dev)
        off += n
        outs, refs = {}, {}
        for r in range(3):
            st = layers[r][0]._a4nx
            before = dict(st["calls"])
            outs[r] = hook.apply(x, ids, w, layers[r][0], limit=10.0).float()
            torch.cuda.synchronize()
            used = [k for k in st["calls"] if st["calls"][k] != before[k]]
            assert used == [kern], f"rank {r}: ran {used}, expected [{kern}]"
            refs[r] = moe_ref(x.float(), ids, w, rank=r)
            case(f"kernel={kern} rows={n} rank={r} vs ref", float((outs[r] - refs[r]).norm() / refs[r].norm()), TOL[act])
        yfull = moe_ref(x.float(), ids, w, rank=None)
        case(f"kernel={kern} rows={n} sum(ranks) vs full ref", float((sum(outs.values()) - yfull).norm() / yfull.norm()), TOL[act])
        case(f"kernel={kern} rows={n} sentinel r1 vs r0", float((outs[1] - refs[0]).norm() / refs[0].norm()), 0.5, ">")

    os.makedirs(A.out, exist_ok=True)
    with open(f"{A.out}/fitq-rankcheck-L{LL}-{act}.json", "w") as jf:
        json.dump({"act": act, "layer": L, "code": A.code, "results": results, "seconds": round(time.time() - t0, 1)}, jf, indent=1)
    bad = [c for c in results if not c["pass"]]
    log(f"FITQ RANK-CHECK act={act}: {len(results) - len(bad)}/{len(results)} PASS in {time.time() - t0:.1f}s")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
