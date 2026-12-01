# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek-V4.1 vision tower in host RAM (ds41-opt3 / opt3-mxfp4).

Installed as ``vllm/models/deepseek_v4_1/common/vision_offload.py`` by ``patch_vision_offload.py``.
Idea from vllm-sm80 (``VLLM_DSV41_OFFLOAD_VISION_EMBED`` / ``VLLM_DSV41_IN_GRAPH_TEXT_EMBED``), re-implemented for
this tree (V1 runner, module ``deepseek_v4_1``):

VLLM_DSV41_OFFLOAD_VISION_EMBED=1 (default 0: nothing here runs, the model is built exactly as before)
  * ``vision`` (ViT) and ``aligner`` are CONSTRUCTED on the host, so they are never allocated on the GPU (moving
    them after loading, as vllm-sm80 does, leaves caching-allocator holes between the language-model weights).
    Their checkpoint tensors load into host parameters, which are pinned after ``process_weights_after_loading``.
    DeepSeek-V4.1-Flash: 0.767 GiB (ViT) + 0.137 GiB (aligner) per rank; at TP3 the ViT runs data-parallel
    (16 heads / 3), so every rank holds a full copy and every rank gets the 0.904 GiB back.
  * An image call (``_process_image_input``) is one ``session``: the first forward of each tower in the session
    uploads its weights from pinned RAM (``non_blocking`` H2D on the current stream: no host sync), later
    forwards in the same session reuse them, and the session end drops the device copies and empties the
    caching allocator. A rank that encodes no image of a data-parallel batch uploads nothing.
  * Text-only steps never call the towers: no hook fires, nothing moves.

VLLM_DSV41_IN_GRAPH_TEXT_EMBED (unset: follows VLLM_DSV41_OFFLOAD_VISION_EMBED; "1"/"0" force it)
  On steps without image rows the V1 runner passes ``inputs_embeds=None`` and the model embeds ``input_ids``
  inside its forward, so the token embedding (and its vocab-parallel all-reduce) is captured in the decode CUDA
  graphs instead of running eagerly before every replay. Needs compilation mode NONE (this deployment);
  otherwise it stays off. Steps with image rows keep the eager ``inputs_embeds`` path and never replay a graph.
"""
from __future__ import annotations

import contextlib
import os
from collections.abc import Iterator, Mapping

import torch
from torch import nn

ENV_OFFLOAD = "VLLM_DSV41_OFFLOAD_VISION_EMBED"
ENV_IGTE = "VLLM_DSV41_IN_GRAPH_TEXT_EMBED"

try:  # vLLM logger inside the engine, stdlib logging in bare unit tests
    from vllm.logger import init_logger

    logger = init_logger(__name__)
except Exception:  # noqa: BLE001
    import logging

    logger = logging.getLogger(__name__)


def offload_enabled() -> bool:
    return os.environ.get(ENV_OFFLOAD, "0") == "1"


def in_graph_text_embed_enabled() -> bool:
    v = os.environ.get(ENV_IGTE, "")
    return offload_enabled() if v == "" else v == "1"


def offload_requested(vllm_config=None) -> bool:
    """The switch, minus configurations that would capture the towers into graphs or offload them twice."""
    if not offload_enabled():
        return False
    cc = getattr(vllm_config, "compilation_config", None)
    if cc is not None and getattr(cc, "cudagraph_mm_encoder", False):
        logger.warning("%s=1 ignored: --compilation-config cudagraph_mm_encoder captures the vision tower "
                       "(its weights must stay resident)", ENV_OFFLOAD)
        return False
    try:
        from vllm.model_executor.offloader import get_offloader

        if get_offloader().supports_tower_offload:
            logger.warning("%s=1 ignored: the active weight offloader already offloads the towers", ENV_OFFLOAD)
            return False
    except Exception:  # noqa: BLE001  (no offloader module / not initialised: nothing else offloads)
        pass
    return True


def build_device(offload: bool):
    """Construction context for the towers: the host when offloading, otherwise a no-op."""
    return torch.device("cpu") if offload else contextlib.nullcontext()


def _first_device(args, kwargs) -> torch.device | None:
    for a in (*args, *kwargs.values()):
        if isinstance(a, torch.Tensor):
            return a.device
    return None


def _host(t: torch.Tensor) -> torch.Tensor:
    if t.is_meta:  # only in the CPU construction test when something was NOT built on the host: leave it visible
        return t
    t = t if t.device.type == "cpu" else t.to("cpu")
    return t if t.is_contiguous() else t.contiguous()


_ALIGN = 512


def _alloc_pinned(nbytes: int) -> torch.Tensor:
    return torch.empty(nbytes, dtype=torch.uint8, pin_memory=True)


def _pack_pinned(slots: list) -> torch.Tensor | None:
    """Move every host tensor into ONE pinned buffer (views keep dtype / shape). Pinning tensor by tensor would go
    through torch's caching host allocator, which rounds every block up to a power of two (~1.5x for the ViT)."""
    total = 0
    for *_, h in slots:
        if not h.is_meta:
            total += -(-h.numel() * h.element_size() // _ALIGN) * _ALIGN
    if total == 0:
        return None
    try:
        flat = _alloc_pinned(total)
    except Exception as e:  # noqa: BLE001  (no CUDA runtime): pageable host memory still works, just synchronously
        logger.warning("DSV41 vision offload: pinned host buffer unavailable (%s); towers stay pageable", e)
        return None
    off = 0
    for i, (owner, attr, p, h) in enumerate(slots):
        if h.is_meta:
            continue
        n = h.numel() * h.element_size()
        v = flat[off:off + n].view(h.dtype).view(h.shape)
        v.copy_(h)
        if p is not None:
            p.data = v
        else:
            owner._buffers[attr] = v
        slots[i] = (owner, attr, p, v)
        off += -(-n // _ALIGN) * _ALIGN
    return flat


class HostTower:
    """One module whose parameters and buffers live in host RAM and visit a device while it runs."""

    def __init__(self, module: nn.Module, name: str, towers: HostTowers):
        self.module, self.name, self.towers = module, name, towers
        self.slots: list[tuple[nn.Module, str, torch.nn.Parameter | None, torch.Tensor]] = []
        seen: set[int] = set()
        for owner in module.modules():
            for attr, p in owner._parameters.items():
                if p is None or id(p) in seen:
                    continue
                seen.add(id(p))
                p.data = _host(p.data)
                self.slots.append((owner, attr, p, p.data))
            for attr, b in list(owner._buffers.items()):
                if b is None:
                    continue
                owner._buffers[attr] = _host(b)
                self.slots.append((owner, attr, None, owner._buffers[attr]))
        self.nbytes = sum(h.numel() * h.element_size() for *_, h in self.slots)
        self.device: torch.device | None = None
        self.uploads = 0
        module.register_forward_pre_hook(self._pre_hook, with_kwargs=True)
        module.register_forward_hook(self._post_hook)

    def host_tensors(self) -> Iterator[torch.Tensor]:
        for *_, h in self.slots:
            yield h

    def upload(self, device: torch.device) -> None:
        if self.device is not None:
            if self.device == device:
                return
            self.release()
        for owner, attr, p, host in self.slots:
            dev = host.to(device=device, non_blocking=True, copy=True)
            if p is not None:
                p.data = dev
            else:
                owner._buffers[attr] = dev
        self.device = device
        self.uploads += 1

    def release(self) -> torch.device | None:
        """Point every parameter / buffer back at its host tensor; the device copies are then unreferenced."""
        dev = self.device
        if dev is None:
            return None
        for owner, attr, p, host in self.slots:
            if p is not None:
                p.data = host
            else:
                owner._buffers[attr] = host
        self.device = None
        return dev

    def _pre_hook(self, module, args, kwargs):
        dev = _first_device(args, kwargs)
        if dev is not None:
            self.upload(dev)
        return None

    def _post_hook(self, module, args, output):
        if self.towers.depth == 0:  # called outside a session: do not keep the copy
            self.release()
        return None


class HostTowers:
    """The towers of one model and the per-call session that bounds their device residency."""

    def __init__(self):
        self.towers: dict[str, HostTower] = {}
        self.depth = 0
        self.pinned: torch.Tensor | None = None  # the one pinned buffer every host tensor is a view of

    @classmethod
    def install(cls, modules: Mapping[str, nn.Module], pin: bool | None = None) -> HostTowers | None:
        if pin is None:
            pin = torch.cuda.is_available()
        self = cls()
        for name, mod in modules.items():
            if not isinstance(mod, nn.Module) or next(mod.parameters(), None) is None:
                continue  # limit 0 -> StageMissingLayer: nothing to keep
            self.towers[name] = HostTower(mod, name, self)
        if not self.towers:
            return None
        if pin:
            slots = [s for t in self.towers.values() for s in t.slots]
            self.pinned = _pack_pinned(slots)
            i = 0
            for t in self.towers.values():
                t.slots, i = slots[i:i + len(t.slots)], i + len(t.slots)
        gib = {n: t.nbytes / (1 << 30) for n, t in self.towers.items()}
        logger.info("DSV41 vision offload: %s kept in %s host RAM (%.3f GiB, 0 B on the GPU); "
                    "uploaded per image call", ", ".join(f"{n} {g:.3f} GiB" for n, g in gib.items()),
                    "pinned" if self.pinned is not None else "pageable", sum(gib.values()))
        return self

    @property
    def nbytes(self) -> int:
        return sum(t.nbytes for t in self.towers.values())

    @contextlib.contextmanager
    def session(self):
        self.depth += 1
        try:
            yield self
        finally:
            self.depth -= 1
            if self.depth == 0:
                devs = [t.release() for t in self.towers.values()]
                if any(d is not None and d.type == "cuda" for d in devs):
                    torch.cuda.empty_cache()  # image steps only: give the transient copies back to the driver
