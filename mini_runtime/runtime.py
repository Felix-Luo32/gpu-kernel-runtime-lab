"""End-to-end orchestration for the deliberately small inference runtime."""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import math
import time
from typing import Iterable

import torch

from .graph_cache import ShapeKeyedGraphCache
from .kv_manager import KVAllocationError, KVManager
from .paged_decode import paged_decode
from .scheduler import AdmissionBatchScheduler, RequestSpec


class MiniRuntime:
    """Scheduler -> KV pages -> custom paged decode -> optional CUDA graphs.

    The output is an attention-shaped synthetic decode value.  No tokenizer,
    model weights, or network server are implied; this is a minimal runtime
    experiment for control-path and kernel integration evidence.
    """

    def __init__(
        self,
        *,
        device: torch.device | str = "cuda",
        total_blocks: int = 96,
        block_size: int = 8,
        kv_heads: int = 2,
        q_heads: int = 4,
        head_dim: int = 16,
        max_pages_per_request: int = 16,
        max_batch_size: int = 4,
        graph_capacity: int = 4,
    ) -> None:
        self.device = torch.device(device)
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        if self.device.type != "cuda":
            raise ValueError("mini runtime benchmark requires CUDA")
        torch.cuda.set_device(self.device)
        self.q_heads = int(q_heads)
        self.head_dim = int(head_dim)
        self.max_pages_per_request = int(max_pages_per_request)
        self.manager = KVManager(
            total_blocks=total_blocks,
            block_size=block_size,
            kv_heads=kv_heads,
            head_dim=head_dim,
            device=self.device,
            prefix_capacity=8,
        )
        self.scheduler = AdmissionBatchScheduler(
            max_batch_size=max_batch_size,
            max_batch_tokens=512,
            max_queue=128,
        )
        self.graph_cache = ShapeKeyedGraphCache(capacity=graph_capacity)
        self.decode_calls = 0
        self.decode_ms: list[float] = []
        self.e2e_events: list[dict[str, object]] = []
        # Load/compile before timed work; this is itself recorded by the
        # harness, not folded into a measured request latency.
        from .paged_decode import _extension
        _extension()

    def _inputs(self, allocations, step: int):
        batch = len(allocations)
        max_blocks = self.max_pages_per_request
        q = torch.empty((batch, self.q_heads, self.head_dim), dtype=torch.float32, device=self.device)
        values = torch.arange(q.numel(), dtype=torch.float32, device=self.device).reshape_as(q)
        seed = float(self.decode_calls * 0.37 + step * 0.13)
        q.copy_(torch.sin(values * 0.031 + seed))
        table = torch.full((batch, max_blocks), -1, dtype=torch.int64, device=self.device)
        lens = torch.empty((batch,), dtype=torch.int64, device=self.device)
        for row, allocation in enumerate(allocations):
            if len(allocation.blocks) > max_blocks:
                raise ValueError("request exceeds graph table capacity")
            table[row, : len(allocation.blocks)] = torch.tensor(
                allocation.blocks, dtype=torch.int64, device=self.device
            )
            lens[row] = allocation.token_count
        return q.contiguous(), self.manager.pool.values, table.contiguous(), lens.contiguous()

    def decode_batch(self, allocations, mode: str, steps: int) -> None:
        if mode not in {"eager", "graph"}:
            raise ValueError(mode)
        for step in range(int(steps)):
            q, pool, table, lens = self._inputs(allocations, step)
            started = time.perf_counter()
            if mode == "graph":
                out = self.graph_cache.run(q, pool, table, lens, paged_decode)
            else:
                out = paged_decode(q, pool, table, lens)
            torch.cuda.synchronize(self.device)
            elapsed = (time.perf_counter() - started) * 1000.0
            if not torch.isfinite(out).all().item():
                raise RuntimeError("paged decode produced non-finite output")
            self.decode_ms.append(elapsed)
            self.decode_calls += 1

    def run_trace(
        self,
        requests: Iterable[RequestSpec],
        *,
        mode: str,
        decode_steps: int = 4,
        label: str = "measured",
    ) -> dict[str, object]:
        requests = list(requests)
        for request in requests:
            self.scheduler.submit(request)
        started = time.perf_counter()
        completed: list[dict[str, object]] = []
        allocation_errors = []
        while self.scheduler.pending:
            batch = self.scheduler.next_batch(
                free_blocks=len(self.manager.pool.free),
                block_size=self.manager.pool.block_size,
            )
            if batch is None:
                # The scheduler either rejected a budget-violating request or
                # has no legal batch.  Never spin silently.
                if self.scheduler.pending:
                    oldest = self.scheduler.pending[0]
                    self.scheduler.pending.popleft()
                    self.scheduler.rejected += 1
                    allocation_errors.append({"request_id": oldest.request_id, "reason": "no_admissible_batch"})
                continue
            allocations = []
            try:
                for request in batch.requests:
                    allocation = self.manager.begin_request(
                        request.request_id,
                        request.prompt_tokens,
                        request.prefix_tokens,
                        request.prefix_key,
                    )
                    allocations.append(allocation)
                self.decode_batch(allocations, mode, decode_steps)
                finished = time.perf_counter()
                for request in batch.requests:
                    e2e_ms = (finished - request.submitted_at) * 1000.0
                    completed.append(
                        {
                            "request_id": request.request_id,
                            "batch_size": len(batch.requests),
                            "prompt_tokens": request.prompt_tokens,
                            "output_tokens": request.output_tokens,
                            "prefix_hit": bool(next(a for a in allocations if a.request_id == request.request_id).prefix_hit),
                            "e2e_ms": e2e_ms,
                            "slo_ms": request.slo_ms,
                            "slo_met": e2e_ms <= request.slo_ms,
                            "status": "success",
                            "phase": label,
                        }
                    )
            except KVAllocationError as exc:
                allocation_errors.append({"request_id": batch.requests[0].request_id, "reason": str(exc)})
            finally:
                for allocation in allocations:
                    self.manager.release_request(allocation.request_id)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        total_output = sum(int(row["output_tokens"]) for row in completed)
        good = sum(bool(row["slo_met"]) for row in completed)
        e2e = [float(row["e2e_ms"]) for row in completed]
        e2e.sort()
        def percentile(p: float) -> float:
            if not e2e:
                return float("nan")
            pos = (len(e2e) - 1) * p
            lo, hi = math.floor(pos), math.ceil(pos)
            return e2e[lo] if lo == hi else e2e[lo] + (e2e[hi] - e2e[lo]) * (pos - lo)
        return {
            "label": label,
            "mode": mode,
            "requests": len(requests),
            "completed": len(completed),
            "failed_or_rejected": len(requests) - len(completed),
            "elapsed_ms": elapsed_ms,
            "request_throughput": 0.0 if elapsed_ms <= 0 else len(completed) / (elapsed_ms / 1000.0),
            "output_token_throughput": 0.0 if elapsed_ms <= 0 else total_output / (elapsed_ms / 1000.0),
            "goodput_requests_per_s": 0.0 if elapsed_ms <= 0 else good / (elapsed_ms / 1000.0),
            "goodput_fraction": 0.0 if not completed else good / len(completed),
            "e2e_ms": {"p50": percentile(0.50), "p95": percentile(0.95), "p99": percentile(0.99)},
            "completed_rows": completed,
            "allocation_errors": allocation_errors,
            "scheduler": self.scheduler.metrics(),
            "kv": self.manager.stats(),
            "graph": self.graph_cache.stats(),
            "decode_step_ms": {
                "count": len(self.decode_ms),
                "mean": 0.0 if not self.decode_ms else sum(self.decode_ms) / len(self.decode_ms),
                "p50": percentile_value(self.decode_ms, 0.50),
                "p95": percentile_value(self.decode_ms, 0.95),
            },
        }


def percentile_value(values: list[float], p: float) -> float:
    if not values:
        return float("nan")
    ordered = sorted(values)
    pos = (len(ordered) - 1) * p
    lo, hi = math.floor(pos), math.ceil(pos)
    return ordered[lo] if lo == hi else ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def make_trace(count: int, *, prefix_groups: int = 4, start: int = 0) -> list[RequestSpec]:
    trace = []
    for i in range(start, start + int(count)):
        group = i % prefix_groups
        suffix = 8 * (1 + i % 3)
        prompt = 32 + suffix
        key = hashlib.sha256(f"shared-context-{group}".encode()).hexdigest()[:24]
        trace.append(
            RequestSpec(
                request_id=f"r{i:04d}",
                prompt_tokens=prompt,
                output_tokens=4,
                prefix_key=key,
                prefix_tokens=32,
                slo_ms=250.0,
            )
        )
    return trace


def run_mode(mode: str, *, warmup: int = 8, measured: int = 16, steps: int = 4) -> dict[str, object]:
    runtime = MiniRuntime()
    warmup_result = runtime.run_trace(make_trace(warmup), mode=mode, decode_steps=steps, label="warmup")
    measured_result = runtime.run_trace(
        make_trace(measured, start=warmup), mode=mode, decode_steps=steps, label="measured"
    )
    return {"mode": mode, "warmup": warmup_result, "measured": measured_result}