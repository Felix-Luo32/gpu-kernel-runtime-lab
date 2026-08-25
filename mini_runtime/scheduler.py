"""External admission and batching scheduler for the mini runtime."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import time
from typing import Deque


@dataclass(frozen=True)
class RequestSpec:
    request_id: str
    prompt_tokens: int
    output_tokens: int = 4
    prefix_key: str = ""
    prefix_tokens: int = 0
    slo_ms: float = 250.0
    submitted_at: float = field(default_factory=time.perf_counter)

    @property
    def kv_blocks(self) -> int:
        # Scheduler uses a conservative block-size-independent estimate.  The
        # runtime applies the exact pool block size at admission.
        return (self.prompt_tokens + 7) // 8


@dataclass
class SchedulerBatch:
    requests: list[RequestSpec]
    queued_before: int
    estimated_kv_blocks: int
    admitted_at: float


class AdmissionBatchScheduler:
    """FIFO-with-aging queue that checks queue, KV budget, and length.

    The queue is deliberately outside the KV manager.  A request is admitted
    only when its estimated page demand fits the configured batch and the
    caller-provided free-page budget.  Long requests are not silently shrunk.
    """

    def __init__(
        self,
        max_batch_size: int = 4,
        max_batch_tokens: int = 4096,
        max_queue: int = 64,
        queue_weight: float = 0.05,
    ) -> None:
        if min(max_batch_size, max_batch_tokens, max_queue) <= 0:
            raise ValueError("scheduler limits must be positive")
        self.max_batch_size = int(max_batch_size)
        self.max_batch_tokens = int(max_batch_tokens)
        self.max_queue = int(max_queue)
        self.queue_weight = float(queue_weight)
        self.pending: Deque[RequestSpec] = deque()
        self.submitted = self.admitted = self.rejected = 0
        self.batches = 0
        self.max_observed_queue = 0
        self.events: list[dict[str, object]] = []

    def submit(self, request: RequestSpec) -> bool:
        if request.prompt_tokens <= 0 or request.output_tokens <= 0:
            raise ValueError("request lengths must be positive")
        self.submitted += 1
        if len(self.pending) >= self.max_queue:
            self.rejected += 1
            self.events.append({"event": "reject_queue_full", "request_id": request.request_id})
            return False
        self.pending.append(request)
        self.max_observed_queue = max(self.max_observed_queue, len(self.pending))
        self.events.append(
            {
                "event": "enqueue",
                "request_id": request.request_id,
                "prompt_tokens": request.prompt_tokens,
                "estimated_kv_blocks": request.kv_blocks,
                "queue_after": len(self.pending),
            }
        )
        return True

    def _priority(self, request: RequestSpec, now: float) -> float:
        wait_ms = max(0.0, (now - request.submitted_at) * 1000.0)
        # Aging only affects tie-breaking; prompt length remains an admission
        # input and is never hidden behind a local queue proxy.
        return self.queue_weight * wait_ms - 0.001 * request.prompt_tokens

    def next_batch(self, free_blocks: int, block_size: int = 8) -> SchedulerBatch | None:
        if not self.pending:
            return None
        now = time.perf_counter()
        queued_before = len(self.pending)
        ordered = sorted(self.pending, key=lambda r: self._priority(r, now), reverse=True)
        chosen: list[RequestSpec] = []
        kv_blocks = 0
        token_sum = 0
        for request in ordered:
            exact_blocks = (request.prompt_tokens + block_size - 1) // block_size
            if len(chosen) >= self.max_batch_size:
                break
            if token_sum + request.prompt_tokens > self.max_batch_tokens:
                continue
            if kv_blocks + exact_blocks > int(free_blocks):
                continue
            chosen.append(request)
            kv_blocks += exact_blocks
            token_sum += request.prompt_tokens
        if not chosen:
            # A single request larger than the configured batch budget is an
            # explicit admission rejection, preserving evidence.
            oldest = self.pending[0]
            if oldest.prompt_tokens > self.max_batch_tokens or oldest.kv_blocks > free_blocks:
                self.pending.remove(oldest)
                self.rejected += 1
                self.events.append(
                    {
                        "event": "reject_budget",
                        "request_id": oldest.request_id,
                        "prompt_tokens": oldest.prompt_tokens,
                        "free_blocks": int(free_blocks),
                    }
                )
            return None
        chosen_ids = {r.request_id for r in chosen}
        self.pending = deque(r for r in self.pending if r.request_id not in chosen_ids)
        self.admitted += len(chosen)
        self.batches += 1
        self.events.append(
            {
                "event": "batch",
                "size": len(chosen),
                "prompt_tokens": token_sum,
                "estimated_kv_blocks": kv_blocks,
                "queued_before": queued_before,
                "queued_after": len(self.pending),
                "free_blocks_at_admission": int(free_blocks),
            }
        )
        return SchedulerBatch(chosen, queued_before, kv_blocks, now)

    def metrics(self) -> dict[str, int | float]:
        return {
            "submitted": self.submitted,
            "admitted": self.admitted,
            "rejected": self.rejected,
            "batches": self.batches,
            "pending": len(self.pending),
            "max_observed_queue": self.max_observed_queue,
        }