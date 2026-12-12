# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1 vision tower + aligner host RAM offload on sm_80.

When ``VLLM_DSV41_OFFLOAD_VISION_EMBED=1`` (default off):
  * ``vision`` (ViT, ~0.767 GiB) and ``aligner`` (~0.137 GiB) are constructed
    directly on CPU (zero CUDA allocation holes), packed into one 512B-aligned
    pinned host buffer after loading, and kept at 0 B GPU VRAM on text steps.
  * On multimodal image calls, ``HostTowers.session()`` uploads weights via
    non-blocking H2D on first forward, reuses them within the call, and drops
    the transient device copies + ``torch.cuda.empty_cache()`` on session exit.
"""
from __future__ import annotations

import contextlib
import os
from collections.abc import Iterator, Mapping

import torch
from torch import nn

ENV_OFFLOAD = "VLLM_DSV41_OFFLOAD_VISION_EMBED"
ENV_IGTE = "VLLM_DSV41_IN_GRAPH_TEXT_EMBED"

try:
    from vllm.logger import init_logger

    logger = init_logger(__name__)
except Exception:
    import logging

    logger = logging.getLogger(__name__)


def offload_enabled() -> bool:
    return os.environ.get(ENV_OFFLOAD, "0") == "1"


def in_graph_text_embed_enabled() -> bool:
    v = os.environ.get(ENV_IGTE, "")
    return offload_enabled() if v == "" else v == "1"


def offload_requested(vllm_config=None) -> bool:
    if not offload_enabled():
        return False
    cc = getattr(vllm_config, "compilation_config", None)
    if cc is not None and getattr(cc, "cudagraph_mm_encoder", False):
        logger.warning(
            "%s=1 ignored: cudagraph_mm_encoder requires resident vision weights",
            ENV_OFFLOAD,
        )
        return False
    try:
        from vllm.model_executor.offloader import get_offloader

        if get_offloader().supports_tower_offload:
            logger.warning(
                "%s=1 ignored: active weight offloader already offloads towers",
                ENV_OFFLOAD,
            )
            return False
    except Exception:
        pass
    return True


def _first_device(args, kwargs) -> torch.device | None:
    for a in (*args, *kwargs.values()):
        if isinstance(a, torch.Tensor):
            return a.device
    return None


def _host(t: torch.Tensor) -> torch.Tensor:
    if t.is_meta:
        return t
    t = t if t.device.type == "cpu" else t.to("cpu")
    return t if t.is_contiguous() else t.contiguous()


_ALIGN = 512


def _alloc_pinned(nbytes: int) -> torch.Tensor:
    return torch.empty(nbytes, dtype=torch.uint8, pin_memory=True)


def _pack_pinned(slots: list) -> torch.Tensor | None:
    """Pack all host tensors into ONE 512B-aligned pinned host buffer."""
    total = 0
    for *_, h in slots:
        if not h.is_meta:
            total += -(-h.numel() * h.element_size() // _ALIGN) * _ALIGN
    if total == 0:
        return None
    try:
        flat = _alloc_pinned(total)
    except Exception as e:
        logger.warning(
            "DSV41 vision offload: pinned buffer unavailable (%s); staying pageable",
            e,
        )
        return None
    off = 0
    for i, (owner, attr, p, h) in enumerate(slots):
        if h.is_meta:
            continue
        n = h.numel() * h.element_size()
        v = flat[off : off + n].view(h.dtype).view(h.shape)
        v.copy_(h)
        if p is not None:
            p.data = v
        else:
            owner._buffers[attr] = v
        slots[i] = (owner, attr, p, v)
        off += -(-n // _ALIGN) * _ALIGN
    return flat


class HostTower:
    """One module whose parameters and buffers live in host RAM and visit CUDA
    during a multimodal forward session."""

    def __init__(self, module: nn.Module, name: str, towers: HostTowers):
        self.module, self.name, self.towers = module, name, towers
        self.slots: list[
            tuple[nn.Module, str, torch.nn.Parameter | None, torch.Tensor]
        ] = []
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
        if self.towers.depth == 0:
            self.release()
        return None


class HostTowers:
    """All host-offloaded towers of one model and their per-call session."""

    def __init__(self):
        self.towers: dict[str, HostTower] = {}
        self.depth = 0
        self.pinned: torch.Tensor | None = None

    @classmethod
    def install(
        cls, modules: Mapping[str, nn.Module], pin: bool | None = None
    ) -> HostTowers | None:
        if pin is None:
            pin = torch.cuda.is_available()
        self = cls()
        for name, mod in modules.items():
            if not isinstance(mod, nn.Module) or next(mod.parameters(), None) is None:
                continue
            self.towers[name] = HostTower(mod, name, self)
        if not self.towers:
            return None
        if pin:
            slots = [s for t in self.towers.values() for s in t.slots]
            self.pinned = _pack_pinned(slots)
            i = 0
            for t in self.towers.values():
                t.slots, i = slots[i : i + len(t.slots)], i + len(t.slots)
        gib = {n: t.nbytes / (1 << 30) for n, t in self.towers.items()}
        logger.info(
            "DSV41 vision offload: %s kept in %s host RAM (%.3f GiB, 0 B on GPU)",
            ", ".join(f"{n} {g:.3f} GiB" for n, g in gib.items()),
            "pinned" if self.pinned is not None else "pageable",
            sum(gib.values()),
        )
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
                    torch.cuda.empty_cache()
