"""lfcpu: run the image's own routed-expert loader on CPU for one (layer, rank) — shared by build_cache.py.

make_owner() builds the attributes Exl3MoEMethod._load_exl3 and its helpers read from the real FusedMoE layer
(TP rank / size, rotation, tile counts, the stacked scale / marker parameters, the per-expert trellis lists, the
prescan plan from the image's own TP-aware _try_prescan_trellis_shapes). normal_load() feeds every routed tensor
of the layer's checkpoint file through _load_exl3 in the iterator's order, exactly as the model's expert loop does
(parameter: the dummy w13_trellis / w2_trellis for trellises, the stacked parameter otherwise; global expert id).
"""
import json
import os
import types

import torch
from torch.nn import Parameter

import vllm_exl3
import vllm_exl3.exl3 as X

vllm_exl3.register()  # the compat patches the engine installs (TP-aware prescan, TP geometry, ...)
E, H, I_FULL = 384, 5120, 2304
PARAMS = ("w13_suh", "w13_svh", "w13_mcg", "w13_mul1", "w2_suh", "w2_svh", "w2_mcg", "w2_mul1")


def model_dir():
    return os.environ["VLLM_EXL3_MODEL_DIR"]


def weight_map():
    return json.load(open(os.path.join(model_dir(), "model.safetensors.index.json")))["weight_map"]


def layer_files(wm, L):
    pre = f"layers.{L}.ffn.experts."
    return sorted({v for k, v in wm.items() if k.startswith(pre)})


def make_owner(L, rank, tp):
    o = types.SimpleNamespace()
    o.layer_name = f"model.layers.{L}.ffn.experts"
    o.prefix = o.layer_name
    o.tp_rank, o.tp_size = rank, tp
    o.use_ep = False
    o.expert_map = None
    o._exl3_mixed_store = None
    o._map_global_expert_id_to_local_expert_id = lambda e: e
    o._exl3_tp_rotation = X.moe_tp_rotation(o, tp)
    chunk = (rank + o._exl3_tp_rotation) % tp
    off, loc = X.aligned_tp_split(I_FULL, chunk, tp, X._moe_tp_align()) if X._moe_tp_align() else \
        (chunk * (I_FULL // tp), I_FULL // tp)
    f16, i32 = torch.float16, torch.int32
    o.w13_suh = Parameter(torch.empty(E, 2, H, dtype=f16), requires_grad=False)
    o.w13_svh = Parameter(torch.empty(E, 2, loc, dtype=f16), requires_grad=False)
    o.w13_mcg = Parameter(torch.zeros(E, 2, 1, dtype=i32), requires_grad=False)
    o.w13_mul1 = Parameter(torch.zeros(E, 2, 1, dtype=i32), requires_grad=False)
    o.w2_suh = Parameter(torch.empty(E, loc, dtype=f16), requires_grad=False)
    o.w2_svh = Parameter(torch.empty(E, H, dtype=f16), requires_grad=False)
    o.w2_mcg = Parameter(torch.zeros(E, 1, dtype=i32), requires_grad=False)
    o.w2_mul1 = Parameter(torch.zeros(E, 1, dtype=i32), requires_grad=False)
    o.w13_trellis = Parameter(torch.empty(0, dtype=torch.int16), requires_grad=False)
    o.w2_trellis = Parameter(torch.empty(0, dtype=torch.int16), requires_grad=False)

    def mk():
        return torch.nn.ParameterList([Parameter(torch.empty(0, dtype=torch.int16), requires_grad=False)
                                       for _ in range(E)])
    o.gate_trellis, o.up_trellis, o.down_trellis = mk(), mk(), mk()
    o._exl3_in_tiles, o._exl3_out_tiles = H // 16, loc // 16
    o._exl3_intermediate_local = loc
    o.starting_expert_offset = 0
    o._exl3_trellis_shapes_pending = X._try_prescan_trellis_shapes(o, E)
    for p in PARAMS + ("w13_trellis", "w2_trellis"):
        getattr(o, p)._exl3_owner = o
    for pl in (o.gate_trellis, o.up_trellis, o.down_trellis):
        for p in pl:
            p._exl3_owner = o
    return o, (off, loc, chunk)


def normal_load(o, L, wm=None):
    """The model's expert loop for one layer, CPU arenas. Returns the number of tensors loaded."""
    from safetensors import safe_open
    wm = wm or weight_map()
    meth = types.SimpleNamespace()
    pre = f"layers.{L}.ffn.experts."
    n = 0
    for fn in layer_files(wm, L):
        with safe_open(os.path.join(model_dir(), fn), framework="pt") as f:
            for name in f.keys():
                if not name.startswith(pre):
                    continue
                eid, wn, suf = name[len(pre):].split(".")
                pfx = "w2" if wn == "w2" else "w13"
                param = getattr(o, f"{pfx}_{suf}")
                ok = X.Exl3MoEMethod._load_exl3(meth, param, f.get_tensor(name), f"model.{pre}{pfx}_{suf}",
                                                shard_id=wn, expert_id=int(eid), return_success=True)
                if not ok:
                    raise RuntimeError(f"_load_exl3 refused {name}")
                n += 1
    return n
