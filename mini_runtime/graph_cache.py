"""Bounded shape-keyed CUDA graph cache used by the mini runtime."""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, asdict
import time
from typing import Callable

import torch


class GraphCacheError(RuntimeError):
    pass


@dataclass(frozen=True)
class ShapeKey:
    batch_size: int
    max_blocks: int
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    block_size: int
    dtype: str
    device_index: int
    device_uuid: str
    layout: str = "q_bhd_pool_n2kbd_table_bn_lens_b"
    op_variant: str = "paged_decode_v1"

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass
class _Entry:
    key: ShapeKey
    graph: torch.cuda.CUDAGraph
    static_q: torch.Tensor
    static_table: torch.Tensor
    static_lens: torch.Tensor
    static_out: torch.Tensor
    created_at: float
    capture_ms: float
    replays: int = 0


class ShapeKeyedGraphCache:
    """LRU cache; a key mismatch can never replay a different graph."""

    def __init__(self, capacity: int = 4) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = int(capacity)
        self.entries: OrderedDict[ShapeKey, _Entry] = OrderedDict()
        self.requests = self.hits = self.misses = self.captures = self.replays = 0
        self.evictions = self.capture_errors = 0

    @staticmethod
    def _uuid(device: torch.device) -> str:
        value = getattr(torch.cuda.get_device_properties(device), "uuid", "")
        return str(value)

    def key_for(
        self,
        q: torch.Tensor,
        pool: torch.Tensor,
        table: torch.Tensor,
        lens: torch.Tensor,
    ) -> ShapeKey:
        if q.device.type != "cuda" or pool.device != q.device or table.device != q.device or lens.device != q.device:
            raise GraphCacheError("all graph inputs must share one CUDA device")
        if q.ndim != 3 or pool.ndim != 5 or table.ndim != 2 or lens.ndim != 1:
            raise GraphCacheError("unexpected paged-decode ranks")
        if not all(x.is_contiguous() for x in (q, pool, table, lens)):
            raise GraphCacheError("graph inputs must be contiguous")
        return ShapeKey(
            batch_size=int(q.shape[0]),
            max_blocks=int(table.shape[1]),
            num_q_heads=int(q.shape[1]),
            num_kv_heads=int(pool.shape[2]),
            head_dim=int(q.shape[2]),
            block_size=int(pool.shape[3]),
            dtype=str(q.dtype).replace("torch.", ""),
            device_index=int(q.device.index if q.device.index is not None else torch.cuda.current_device()),
            device_uuid=self._uuid(q.device),
        )

    def run(
        self,
        q: torch.Tensor,
        pool: torch.Tensor,
        table: torch.Tensor,
        lens: torch.Tensor,
        operation: Callable[[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
    ) -> torch.Tensor:
        self.requests += 1
        key = self.key_for(q, pool, table, lens)
        entry = self.entries.get(key)
        if entry is not None:
            self.hits += 1
            self.replays += 1
            self.entries.move_to_end(key)
            entry.static_q.copy_(q)
            entry.static_table.copy_(table)
            entry.static_lens.copy_(lens)
            entry.graph.replay()
            entry.replays += 1
            return entry.static_out.clone()
        self.misses += 1
        static_q = torch.empty_like(q)
        static_table = torch.empty_like(table)
        static_lens = torch.empty_like(lens)
        static_q.copy_(q)
        static_table.copy_(table)
        static_lens.copy_(lens)
        graph = torch.cuda.CUDAGraph()
        torch.cuda.synchronize(q.device)
        started = time.perf_counter()
        try:
            # One eager warm-up initializes the extension and allocator before
            # capture; the captured invocation below is still the path replayed
            # by every hit.  Capture is bound explicitly to the current stream.
            capture_stream = torch.cuda.Stream(device=q.device)
            with torch.cuda.stream(capture_stream):
                warmup_out = operation(static_q, pool, static_table, static_lens)
            capture_stream.synchronize()
            del warmup_out
            with torch.cuda.graph(graph, stream=capture_stream):
                static_out = operation(static_q, pool, static_table, static_lens)
        except Exception as exc:
            self.capture_errors += 1
            raise GraphCacheError(f"capture failed for {key.as_dict()}: {exc}") from exc
        capture_ms = (time.perf_counter() - started) * 1000.0
        entry = _Entry(key, graph, static_q, static_table, static_lens, static_out, time.time(), capture_ms)
        self.entries[key] = entry
        self.captures += 1
        # Capture records the executable but does not execute it.  Replay once
        # on the miss so the miss result obeys the same output contract as a
        # hit and can be compared against eager execution.
        entry.graph.replay()
        while len(self.entries) > self.capacity:
            self.entries.popitem(last=False)
            self.evictions += 1
        return static_out.clone()

    def stats(self) -> dict[str, int | float]:
        return {
            "requests": self.requests,
            "hits": self.hits,
            "misses": self.misses,
            "captures": self.captures,
            "replays": self.replays,
            "evictions": self.evictions,
            "capture_errors": self.capture_errors,
            "entries": len(self.entries),
            "hit_rate": 0.0 if not self.requests else self.hits / self.requests,
        }