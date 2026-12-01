"""Opt-in DSv4.1 scheduler fairness; standard library only.

Charge work when ISSUED, then reconcile against FIFO completion intervals.
This is service-time accounting, not a timer started when schedule() is called:
the latter would charge the previous GPU batch to the next async decision.
Generators always remain eligible. Only unfinished readers take the existing
zero-token/continue path, before allocation or speculative-token consumption.
"""
from __future__ import annotations

import json
import logging
import math
import os
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Config:
    share: float = 0.5
    chunk: int = 256
    max_decode_steps: int = 128
    trace: bool = False

    def __post_init__(self):
        if not math.isfinite(self.share) or not 0 < self.share < 1:
            raise ValueError("DSV41_FAIR_DECODE_SHARE must be finite and in (0, 1)")
        if self.chunk < 1 or self.max_decode_steps < 1:
            raise ValueError("DSV41_FAIR_CHUNK and DSV41_FAIR_MAX_DECODE_STEPS must be positive")


def from_env(env=None):
    env = os.environ if env is None else env
    switch = env.get("DSV41_FAIR", "0")
    if switch == "0":
        return None  # Do not even parse the tuning knobs when disabled.
    if switch != "1":
        raise ValueError("DSV41_FAIR must be 0 or 1")
    return FairPolicy(Config(
        share=float(env.get("DSV41_FAIR_DECODE_SHARE", "0.5")),
        chunk=int(env.get("DSV41_FAIR_CHUNK", "256")),
        max_decode_steps=int(env.get("DSV41_FAIR_MAX_DECODE_STEPS", "128")),
        trace=env.get("DSV41_FAIR_TRACE", "0") == "1",
    ))


def decode_ready(r, step, max_model_len):
    """Mirror the TP, text-only running-loop eligibility gates, not GPU state."""
    return (
        not r.is_prefill_chunk
        and step >= r.next_decode_eligible_step
        and r.num_tokens_with_spec + r.num_output_placeholders > r.num_computed_tokens
        and r.num_computed_tokens < max_model_len - 1
        and not (
            r.num_output_placeholders > 0
            and r.num_computed_tokens + 2 - r.num_output_placeholders
            >= r.num_prompt_tokens + r.max_tokens
        )
    )


@dataclass
class Turn:
    epoch: int
    active: bool
    allow_prefill: bool
    chunk: int
    readers: set[str] = field(default_factory=set)

    def limit(self, req_id, reader, count, scheduled):
        if reader:
            self.readers.add(req_id)
        if not self.active or not reader:
            return count
        if not self.allow_prefill:
            return 0
        # Recompute from the actual plan: a same-step preemption can remove
        # allocations. Neither failed allocations nor removed rows are charged.
        used = sum(n for rid, n in scheduled.items() if rid in self.readers)
        return min(count, max(0, self.chunk - used))


@dataclass(frozen=True)
class Reservation:
    epoch: int
    active: bool
    issued: float
    predicted: float
    prefill_tokens: int
    decoders: int
    coefficient: float


class FairPolicy:
    def __init__(self, config=Config()):
        self.config = config
        self.active = False
        self.epoch = 0
        self.debt = 0.0
        self.decode_steps = 0
        self.pending: dict[int, Reservation] = {}
        self.last_completion: float | None = None
        # Seconds: historical measured costs from recipe/patches/dsv41_dynk.py,
        # k=5, R=1..4 (R=3 interpolated there). Seeds only; completions train them.
        self.decode_cost = {0: 0.020, 1: 0.0166, 2: 0.0248, 3: 0.0310, 4: 0.0371}
        # Conservative initial estimate from brief's 1.2-1.5 s / 2048 rows.
        self.prefill_per_token = 0.00075

    def validate(self, scheduler):
        # Deliberately scoped to the owner's text-only, single-PP-stage MRV1
        # engine. Reject unsupported configurations rather than silently claim
        # draft continuity/eligibility for another runner or connector.
        if (scheduler.use_pp or scheduler.use_v2_model_runner
                or scheduler.connector is not None or scheduler.ec_connector is not None
                or scheduler.is_encoder_decoder or scheduler.is_mm_encoder_only
                or scheduler.has_mamba_layers
                or not scheduler.scheduler_config.enable_chunked_prefill):
            raise ValueError("DSV41_FAIR requires text-only MRV1, PP=1, chunked prefill, no KV/EC connector or Mamba")
        spec = scheduler.vllm_config.speculative_config
        slots = spec.max_num_new_slots_for_drafting if spec is not None else 0
        decode_rows = scheduler.max_num_running_reqs * (1 + scheduler.num_spec_tokens)
        if (self.config.chunk + decode_rows > scheduler.max_num_scheduled_tokens
                or self.config.chunk + decode_rows + scheduler.max_num_running_reqs * slots
                > scheduler.scheduler_config.max_num_batched_tokens):
            raise ValueError("DSV41_FAIR_CHUNK must leave budget for all decodes and drafting slots")

    def start(self, running, waiting, step, max_model_len):
        readers = {r.request_id for r in running if r.is_prefill_chunk}
        active = bool(readers or waiting) and any(
            decode_ready(r, step, max_model_len) for r in running
        )
        if active != self.active:
            # Old in-flight batches still update cost estimates, but cannot
            # debit a new contention period after abort/finish/preemption.
            self.epoch += 1
            self.active = active
            self.debt = 0.0
            self.decode_steps = 0
        self.debt = max(0.0, self.debt)  # no banked credit from unrelated work
        prefill_pending = any(
            p.active and p.epoch == self.epoch and p.prefill_tokens
            for p in self.pending.values()
        )
        allow = not active or (not prefill_pending and (
            self.debt <= 0 or self.decode_steps >= self.config.max_decode_steps
        ))
        return Turn(self.epoch, active, allow, self.config.chunk, readers)

    def issue(self, key, turn, scheduled, now, *, positions=None, drafts=None):
        if not scheduled:
            # No work charged; retry a reader on the next pass if a decoder
            # became unschedulable (e.g. allocation/preemption).
            self.debt = 0.0
            return
        if key in self.pending:
            raise RuntimeError("duplicate fair scheduling reservation")
        prefill = sum(n for rid, n in scheduled.items() if rid in turn.readers)
        decoders = sum(rid not in turn.readers for rid in scheduled)
        base = self.decode_cost.get(decoders, self.decode_cost[4])
        predicted = base + prefill * self.prefill_per_token
        # A fraction of batch decode speed is not a fraction of solo speed.
        # Approximate the latter using learned batch/solo step-cost ratio.
        # Assumption: comparable accepted tokens per request per decode step.
        # Reserve at least 5% for readers even if the requested solo target is
        # infeasible; max_decode_steps independently bounds reader opportunities.
        target_share = min(.95, self.config.share * base / self.decode_cost[1])
        coefficient = target_share / (1 - target_share) if prefill else -1.0
        reservation = Reservation(turn.epoch, turn.active, now, predicted,
                                  prefill, decoders, coefficient)
        self.pending[key] = reservation
        if turn.active:
            self.debt += coefficient * predicted
            self.decode_steps = 0 if prefill else self.decode_steps + 1
        self._log("issue", key=key, active=turn.active, epoch=turn.epoch,
                  prefill=prefill, decoders=decoders, tokens=dict(scheduled),
                  positions=positions, drafts=drafts,
                  target_share=target_share, predicted=predicted, debt=self.debt, now=now)

    def complete(self, key, now):
        p = self.pending.pop(key, None)
        if p is None:  # empty scheduler output
            return
        # FIFO GPU completion spacing; exclude idle time before submission.
        # This is a host-side service-time proxy, not CUDA event timing.
        start = max(p.issued, self.last_completion or p.issued)
        elapsed = max(0.000001, now - start)
        self.last_completion = now
        if p.active and self.active and p.epoch == self.epoch:
            self.debt += p.coefficient * (elapsed - p.predicted)
        if p.prefill_tokens:
            base = self.decode_cost.get(p.decoders, self.decode_cost[4])
            sample = max(0.000001, (elapsed - base) / p.prefill_tokens)
            self.prefill_per_token = 0.8 * self.prefill_per_token + 0.2 * sample
        elif p.decoders:
            old = self.decode_cost.get(p.decoders, self.decode_cost[4])
            self.decode_cost[p.decoders] = 0.8 * old + 0.2 * elapsed
        self._log("complete", key=key, epoch=p.epoch, elapsed=elapsed,
                  prefill=p.prefill_tokens, decoders=p.decoders, debt=self.debt, now=now)

    def _log(self, event, **fields):
        if self.config.trace:
            logging.getLogger("vllm.dsv41.fair").info(
                "DSV41_FAIR %s", json.dumps(dict(event=event, **fields), sort_keys=True)
            )
