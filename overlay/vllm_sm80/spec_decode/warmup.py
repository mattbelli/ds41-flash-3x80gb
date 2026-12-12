# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Boot-time compile of the speculative-decoding Triton kernels that no boot
dummy run reaches (model runner V2).

Ported to upstream 5799338f25:
  - ``prepare_dflash_inputs`` added ``block_stride`` between ``block_size`` and
    ``cp_rank`` (plus ``num_reqs_override``). Passing all args by keyword
    prevents positional shifts that cause OOB Triton writes.
  - ``rejection_sample`` passes ``draft_temperature`` when present on states.
"""

from typing import TYPE_CHECKING

import torch

from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.triton_utils import triton

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

logger = init_logger(__name__)

# The prepare kernel's BLOCK_SIZE cap (prepare_dflash_inputs).
_MAX_PREPARE_BLOCK = 256


def prepare_block_sizes(num_query_per_req: int, max_num_tokens: int) -> list[tuple[int, int]]:
    """Every BLOCK_SIZE ``prepare_dflash_inputs`` can pick, with the query
    length that picks it: ``min(256, next_pow2(q + num_query_per_req))`` for
    ``1 <= q <= max_num_tokens``."""
    out = []
    block = triton.next_power_of_2(1 + num_query_per_req)
    while block <= _MAX_PREPARE_BLOCK:
        q = max(1, block // 2 + 1 - num_query_per_req)
        if q > max_num_tokens:
            break
        out.append((block, q))
        block *= 2
    return out


def warmup_before_capture(runner: "GPUModelRunner", profile_only: bool) -> None:
    """:func:`warmup_spec_decode` from the fork runner's ``capture_model``
    (``vllm_sm80/worker/graph_mem_worker.py``): the worker calls it right
    after the runner's warmup steps, which run only with JIT warmup on.
    Profiling captures (``profile_only``) skip it."""
    if profile_only or not runner.vllm_config.kernel_config.enable_jit_warmup:
        return
    warmup_spec_decode(runner)


def warmup_spec_decode(runner: "GPUModelRunner") -> None:
    from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator

    speculator = getattr(runner, "speculator", None)
    if (
        not isinstance(speculator, DSparkSpeculator)
        or not runner.is_last_pp_rank
        or not current_platform.is_cuda()
        or not current_platform.is_device_capability_family(80)
    ):
        return
    try:
        _warm_rejection_sampler(runner, speculator)
        _warm_dflash_prepare(runner, speculator)
    except Exception:
        logger.warning(
            "Speculative-decoding kernel warmup failed; those kernels compile "
            "on first use instead.",
            exc_info=True,
        )
        return
    torch.accelerator.synchronize()


def _warm_rejection_sampler(runner, speculator) -> None:
    from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import (
        rejection_sample,
    )

    sampler = getattr(runner, "rejection_sampler", None)
    if sampler is None:
        return
    n = sampler.num_speculative_steps + 1
    dev = runner.device
    # compute_logits' output (full vocabulary, head dtype), without its
    # TP gather.
    model_config = runner.model_config
    logits = torch.zeros(
        n, model_config.get_vocab_size(), dtype=model_config.head_dtype, device=dev
    )
    idx_mapping = torch.zeros(1, dtype=torch.int64, device=dev)
    expanded_idx_mapping = torch.zeros(n, dtype=torch.int64, device=dev)
    expanded_local_pos = torch.arange(n, dtype=torch.int32, device=dev)
    cu_num_logits = torch.tensor([0, n], dtype=torch.int32, device=dev)
    draft_sampled = runner.input_buffers.input_ids.new_zeros(n)
    pos = runner.input_buffers.positions.new_zeros(n)
    states = sampler.sampler.sampling_states
    processed = torch.empty_like(logits, dtype=torch.float32).copy_(logits)
    extra_kw: dict = {}
    draft_temp = getattr(states, "draft_temperature", None)
    if draft_temp is not None:
        extra_kw["draft_temperature"] = draft_temp.gpu
    # The arguments RejectionSampler._verify passes.
    for target_logits in (logits, processed):
        rejection_sample(
            target_logits,
            speculator.draft_logits,
            draft_sampled,
            cu_num_logits,
            pos,
            idx_mapping,
            expanded_idx_mapping,
            expanded_local_pos,
            states.temperature.gpu,
            states.seeds.gpu,
            sampler.num_speculative_steps,
            sampler.synthetic_conditional_rates,
            use_fp64=sampler.sampler.use_fp64_gumbel,
            use_block_verification=sampler.use_block_verification,
            **extra_kw,
            **sampler._watermarking_kwargs(
                draft_sampled, expanded_idx_mapping, expanded_local_pos
            ),
        )


def _warm_dflash_prepare(runner, speculator) -> None:
    import inspect

    from vllm.v1.worker.gpu.input_batch import InputBatch
    from vllm.v1.worker.gpu.spec_decode.dflash.speculator import (
        DFlashSpeculator,
        prepare_dflash_inputs,
    )

    if not isinstance(speculator, DFlashSpeculator):
        return
    dev = runner.device
    num_sampled = torch.ones(1, dtype=torch.int32, device=dev)
    num_rejected = torch.zeros(1, dtype=torch.int32, device=dev)
    tables = speculator.block_tables
    sig_params = inspect.signature(prepare_dflash_inputs).parameters
    for _, q in prepare_block_sizes(
        speculator.num_query_per_req, runner.max_num_tokens
    ):
        batch = InputBatch.make_dummy(1, q, runner.input_buffers)
        # Match DFlashSpeculator.propose exactly using keyword args.
        for i, gid in enumerate(speculator.draft_kv_cache_group_ids):
            block_stride = tables.block_sizes[gid]
            attn_groups = getattr(speculator, "attn_groups", None)
            if attn_groups is not None:
                group = attn_groups[gid][0]
                if getattr(group, "kernel_block_stride", None):
                    assert group.kernel_block_size is not None
                    block_stride = group.kernel_block_stride * group.kernel_block_size
            kwargs = dict(
                input_buffers=speculator.input_buffers,
                query_slot_mapping=tables.slot_mappings[gid],
                context_positions=speculator.context_positions,
                context_slot_mapping=speculator._context_slot_mappings[i],
                sample_indices=speculator.sample_indices,
                sample_pos=speculator.sample_pos,
                sample_idx_mapping=speculator.sample_idx_mapping,
                temperature=speculator.temperature,
                seeds=speculator.seeds,
                input_batch=batch,
                num_sampled=num_sampled,
                num_rejected=num_rejected,
                last_sampled=runner.req_states.last_sampled_tokens,
                next_prefill_tokens=runner.req_states.next_prefill_tokens,
                input_temperature=runner.sampler.sampling_states.temperature.gpu,
                input_seeds=runner.sampler.sampling_states.seeds.gpu,
                block_table=tables.input_block_tables[gid],
                block_size=tables.block_sizes[gid],
                cp_rank=tables.cp_rank,
                cp_size=speculator.dcp_size,
                cp_interleave=tables.cp_interleave,
                parallel_drafting_token_id=speculator.parallel_drafting_token_id,
                num_query_per_req=speculator.num_query_per_req,
                num_speculative_steps=speculator.num_speculative_steps,
                max_num_reqs=speculator.max_num_reqs,
                max_num_tokens=speculator.max_num_tokens,
                max_model_len=speculator.max_model_len,
                sample_from_anchor=speculator.sample_from_anchor,
            )
            if "block_stride" in sig_params:
                kwargs["block_stride"] = block_stride
            if "num_reqs_override" in sig_params:
                kwargs["num_reqs_override"] = 1
            prepare_dflash_inputs(**kwargs)
