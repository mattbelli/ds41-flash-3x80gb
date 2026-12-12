# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Early Engram gathers and projection beside decoder compute.

The lookup and WKV projection depend only on this step's hashes. Issue them
before decoder compute and join each layer's own completion at injection.

They run on a stream of their own, shared by the Engram layers so their
lookups take turns. The shared-expert projections run on the registered
auxiliary stream; queued there, every Engram layer's lookup, gathers and WKV
would sit in front of the first decoder layer's shared expert, and that
layer's MoE output would wait for the last Engram layer's projection.

An EXL3 WKV projection stays on the registered auxiliary stream: EXL3 picks
its scratch by stream (scratch[1] there, scratch[0] on any other stream), so
on a third stream it would share the main stream's scratch. There the shared
experts cannot overlap it; no third scratch is needed.

vllm-ampere-next overlay fixes:
1. Override ``EarlyEngram.forward`` so ``self._project_kv(hash_ids)`` is
   consumed directly (upstream vLLM 5799338f25 ``common/engram.py`` dropped
   the ``project_kv`` hook).
2. Guard multi-stream PyNccl safety in ``_can_early_project``: when
   ``engram.embed`` uses PyNccl ``all_gather`` on ``_prefetch_stream`` (no
   custom column gather and ``tp_size > 1``), only project early when the
   main stream's TP all-reduces at ``num_tokens`` bypass PyNccl (e.g.
   ``flags_tp3`` ring3 up to 512 KB / kPair up to 64 KB, ``ca_comm``, or
   ``hostshm_comm``) or when PyNccl has a dedicated stream communicator.
   Prefill chunks and larger steps automatically fall back to standard async
   lookup + inline gather/WKV, preventing concurrent NCCL collectives on the
   same ``ncclComm_t`` across streams.
"""

from itertools import islice

import torch

from vllm.models.deepseek_v41.common.engram import Engram
from vllm.utils.torch_utils import aux_stream, current_stream
from vllm_sm80.models.deepseek_v41.sm80_engram_projection import project_rows

_STREAMS: dict[int, torch.cuda.Stream] = {}


def _projection_stream(engram: Engram) -> torch.cuda.Stream | None:
    """The stream an Engram's early lookup and projection run on (module doc),
    or None when an EXL3 projection has no registered auxiliary stream."""
    from vllm_sm80.kernels.exl3.quant import Exl3LinearMethod

    if isinstance(getattr(engram.wkv, "quant_method", None), Exl3LinearMethod):
        return aux_stream()
    index = torch.cuda.current_device()
    stream = _STREAMS.get(index)
    if stream is None:
        stream = _STREAMS[index] = torch.cuda.Stream(device=index)
    return stream


def _can_early_project(engram: Engram, num_tokens: int) -> bool:
    """Whether projecting early on ``_prefetch_stream`` is free of concurrent
    PyNccl contention on the shared TP communicator (metadata-only, graph-safe)."""
    tp_size = getattr(engram.embed_tokens, "tp_size", 1)
    if tp_size <= 1 or getattr(engram, "_gather_columns", None) is not None:
        return True
    try:
        from vllm.distributed.parallel_state import get_tp_group

        tp = get_tp_group()
        comm = getattr(tp, "device_communicator", None)
    except Exception:
        # Offline / mock CPU tests without initialized process groups.
        return True
    if comm is None:
        return True
    pynccl = getattr(comm, "pynccl_comm", None)
    if pynccl is None or getattr(pynccl, "disabled", False):
        return True
    stream = getattr(engram, "_prefetch_stream", None)
    stream_comms = getattr(pynccl, "_stream_comms", None)
    if (
        stream is not None
        and isinstance(stream_comms, dict)
        and getattr(stream, "cuda_stream", None) in stream_comms
    ):
        return True
    # Activation all-reduce size on the main stream for this step: [T, dim] BF16.
    dim = int(getattr(engram, "dim", 5120))
    act_bytes = int(num_tokens) * dim * 2
    if act_bytes <= 0 or act_bytes % 16 != 0:
        return False
    # Host-staged AR bypasses PyNccl up to max_size.
    host = getattr(comm, "hostshm_comm", None)
    if host is not None and not getattr(host, "disabled", True):
        if act_bytes <= int(getattr(host, "max_size", 0)):
            return True
    # TP3 P2P FlagsAllreduce (ring3 / kPair / sym) bypasses PyNccl when both
    # BF16 MoE/residual AND round-once wo_b stay within their byte caps.
    flags_tp3 = getattr(comm, "_flags_tp3", None)
    if flags_tp3 is not None:
        bf16_cap = int(getattr(comm, "_flags_tp3_max_bytes", 0))
        ro_cap = int(getattr(comm, "_flags_tp3_round_once_max_bytes", bf16_cap))
        if act_bytes <= min(bf16_cap, ro_cap):
            return True
    # TP2/4/6/8 CustomAllreduce bypasses PyNccl below max_size.
    ca = getattr(comm, "ca_comm", None)
    if ca is not None and not getattr(ca, "disabled", True):
        if act_bytes < int(getattr(ca, "max_size", 0)):
            return True
    return False


class EarlyEngram(Engram):
    """An Engram with one outstanding projection, consumed by its forward."""

    @classmethod
    def adopt(cls, engram: Engram) -> None:
        if engram.use_sequence_parallel or engram._batch is not None:
            raise ValueError("early Engram requires unbatched TP projection")
        if engram.embed_tokens.dp_size != 1:
            raise ValueError("early Engram requires TP-only table sharding")
        stream = _projection_stream(engram)
        if stream is None:
            raise ValueError(
                "early Engram with an EXL3 projection requires the registered "
                "auxiliary stream"
            )
        engram.__class__ = cls
        engram._prefetch_stream = stream
        engram._prefetch_done = torch.cuda.Event()
        engram._projection_done = torch.cuda.Event()
        engram._early_kv = None

    def prepare_embeddings(self, hash_ids: torch.Tensor) -> None:
        if self._early_kv is not None:
            raise RuntimeError("previous Engram projection was not consumed")
        if not _can_early_project(self, hash_ids.shape[0]):
            # Prefill / large steps where main stream may invoke PyNccl: keep
            # upstream's async host lookup on _prefetch_stream, and run the
            # TP all-gather + WKV inline on main at layer injection.
            super().prepare_embeddings(hash_ids)
            return
        stream = self._prefetch_stream
        assert stream is not None
        stream.wait_stream(current_stream())
        hash_ids.record_stream(stream)
        with torch.cuda.stream(stream):
            # Keep lookup, both gathers and WKV on the projection stream,
            # including large lookups that the upstream helper runs inline.
            super().prepare_embeddings(hash_ids)
            self._early_kv = project_rows(self, hash_ids)
            self._projection_done.record(stream)

    def _project_kv(self, hash_ids: torch.Tensor) -> torch.Tensor:
        kv = self._early_kv
        if kv is None or kv.shape[0] != hash_ids.shape[0]:
            raise RuntimeError("Engram projection missing for this step's rows")
        stream = current_stream()
        stream.wait_event(self._projection_done)
        # The tensor was allocated on the projection stream. Its last reader
        # runs on main; retain its storage through that reader before a later
        # allocation on the projection stream.
        kv.record_stream(stream)
        self._early_kv = None
        return kv

    def forward(
        self,
        hidden_states: torch.Tensor,
        hash_ids: torch.Tensor,
        token_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self._early_kv is None:
            return super().forward(hidden_states, hash_ids, token_mask)
        kv = self._project_kv(hash_ids)
        if self._gather_columns is not None:
            kv = self._gather_columns(kv)
        num_kv_tokens = hash_ids.shape[0]
        assert token_mask is None or token_mask.shape == (num_kv_tokens,)
        return self._post_wkv(hidden_states, kv, token_mask, num_kv_tokens)


def adopt_early_engram(model) -> None:
    """Enable early gathers only for a topology with one forward in flight."""
    if model.vllm_config.parallel_config.use_ubatching:
        raise ValueError("early Engram does not support microbatching")
    mode = model.vllm_config.compilation_config.cudagraph_mode
    if mode is not None and mode.has_piecewise_cudagraphs():
        raise ValueError(
            "early Engram requires eager or full CUDA graphs; "
            "piecewise capture cannot retain a side-stream fork across breaks"
        )
    for layer in islice(model.layers, model.start_layer, model.end_layer):
        engram = getattr(layer, "engram", None)
        if engram is not None:
            EarlyEngram.adopt(engram)
