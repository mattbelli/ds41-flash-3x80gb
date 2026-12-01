#!/usr/bin/env python3
"""Anchored, fail-closed, idempotent patch for the supplied installed scheduler.

Usage: python3 patch_fair_sched.py /path/to/scheduler.py
Install dsv41_fair.py alongside scheduler.py (the Dockerfile does this).
All replacements are validated in memory before the target is written.
"""
import ast
import hashlib
from pathlib import Path
import sys


MARKER = "# dsv41 fair v1"
# Set below to the exact input shipped with this task. This intentionally
# refuses another image's scheduler even if its local anchors happen to match.
ORIGINAL_SHA256 = "65bf93b2c75ef3bc39e526367af220e46a6c963bb6153fea2b494478eeb3e70d"


def insert_after(anchor, addition):
    return anchor, anchor + addition


EDITS = [
    insert_after(
        "from hybrid import dsv41_dynk as _dsv41_dynk  # dsv41 dynk\n",
        "from vllm.v1.core.sched import dsv41_fair as _dsv41_fair  # dsv41 fair v1\n",
    ),
    insert_after(
        "        self._inflight_prefills: set[Request] = set()\n",
        "\n        self._dsv41_fair = _dsv41_fair.from_env()\n"
        "        if self._dsv41_fair is not None:\n"
        "            self._dsv41_fair.validate(self)\n",
    ),
    insert_after(
        "        # First, schedule the RUNNING requests.\n",
        "        fair_turn = None\n"
        "        if self._dsv41_fair is not None:\n"
        "            fair_turn = self._dsv41_fair.start(\n"
        "                self.running, bool(self.waiting or self.skipped_waiting),\n"
        "                self.current_step, self.max_model_len,\n"
        "            )\n",
    ),
    insert_after(
        "            num_new_tokens = min(\n"
        "                num_new_tokens, token_budget, input_budget - draft_slots\n"
        "            )\n",
        "            if fair_turn is not None:\n"
        "                num_new_tokens = fair_turn.limit(\n"
        "                    request.request_id, request.is_prefill_chunk,\n"
        "                    num_new_tokens, num_scheduled_tokens,\n"
        "                )\n"
        "                if num_new_tokens == 0:\n"
        "                    # Same unscheduled-running path as budget exhaustion:\n"
        "                    # preserve KV, counters and drafts; do not preempt.\n"
        "                    req_index += 1\n"
        "                    continue\n",
    ),
    insert_after(
        "                    num_new_tokens = request.num_tokens - num_computed_tokens\n",
        "                    if fair_turn is not None:\n"
        "                        fair_budget = fair_turn.limit(\n"
        "                            request_id, num_new_tokens > 1,\n"
        "                            request_token_budget, num_scheduled_tokens,\n"
        "                        )\n"
        "                        if fair_budget == 0:\n"
        "                            # Skip readers after prefix lookup so fully\n"
        "                            # cached decodes behind them remain eligible.\n"
        "                            request_queue.pop_request()\n"
        "                            step_skipped_waiting.prepend_request(request)\n"
        "                            continue\n"
        "                        request_token_budget = fair_budget\n",
    ),
    insert_after(
        "        with record_function_or_nullcontext(\"schedule: update_after_schedule\"):\n",
        "            if fair_turn is not None:\n"
        "                self._dsv41_fair.issue(\n"
        "                    id(scheduler_output), fair_turn, num_scheduled_tokens,\n"
        "                    scheduled_timestamp,\n"
        "                    positions={rid: self.requests[rid].num_computed_tokens\n"
        "                               for rid in num_scheduled_tokens},\n"
        "                    drafts={rid: len(ids) for rid, ids\n"
        "                            in scheduled_spec_decode_tokens.items()},\n"
        "                )\n",
    ),
    insert_after(
        "    ) -> dict[int, EngineCoreOutputs]:\n"
        "        sampled_token_ids = model_runner_output.sampled_token_ids\n",
        "        if self._dsv41_fair is not None:\n"
        "            self._dsv41_fair.complete(id(scheduler_output), time.monotonic())\n",
    ),
]


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def patch(text):
    original = text
    already = MARKER in text
    if already:
        # A marker alone is insufficient: every entire replacement must exist
        # exactly once, and removing all of them must recover the pinned input.
        for old, new in reversed(EDITS):
            if original.count(new) != 1:
                raise ValueError(f"partial/corrupt fair patch: expected one {new[:90]!r}")
            original = original.replace(new, old, 1)
    if sha(original) != ORIGINAL_SHA256:
        raise ValueError(f"wrong scheduler base SHA256: {sha(original)}; expected {ORIGINAL_SHA256}")
    result = original
    for old, new in EDITS:
        if result.count(old) != 1:
            raise ValueError(f"anchor count {result.count(old)}, expected one: {old[:90]!r}")
        result = result.replace(old, new, 1)
    ast.parse(result, feature_version=(3, 12))
    compile(result, "scheduler.py", "exec")
    if already and result != text:
        raise ValueError("patched scheduler differs from the complete expected patch")
    return result


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: patch_fair_sched.py /path/to/scheduler.py")
    path = Path(sys.argv[1])
    source = path.read_text()
    try:
        result = patch(source)
    except (ValueError, SyntaxError) as exc:
        raise SystemExit(f"patch_fair_sched: {exc}") from exc
    if result != source:
        path.write_text(result)
    print(f"patch_fair_sched: {'already applied' if result == source else 'applied'}: {path}")


if __name__ == "__main__":
    main()
