"""Small reference-counted paged KV block manager for the mini runtime.

This module is intentionally independent of vLLM/SGLang.  It owns a fixed
logical page pool and a CUDA tensor whose pages are addressed through explicit
block tables.  Prefix entries are *estimated reusable pages*, not claims about
an engine's private residency.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import hashlib
import math
from typing import Iterable

import torch


class KVAllocationError(RuntimeError):
    pass


class KVInvariantError(AssertionError):
    pass


@dataclass(frozen=True)
class Allocation:
    request_id: str
    blocks: tuple[int, ...]
    token_count: int
    prefix_hit: bool
    owners: tuple[str, ...]


@dataclass
class PrefixEntry:
    key: str
    token_count: int
    blocks: tuple[int, ...]
    cache_owner: str
    hits: int = 0
    last_access: int = 0


class BlockPool:
    """Fixed pages, explicit owners and reference counts.

    Invariants are checked after every mutation: free/active partition, owner
    table shape, and reference-count agreement.  Allocation is transactional:
    an insufficient request leaves every field untouched.
    """

    def __init__(
        self,
        total_blocks: int = 128,
        block_size: int = 8,
        kv_heads: int = 2,
        head_dim: int = 16,
        device: torch.device | str = "cpu",
    ) -> None:
        if min(total_blocks, block_size, kv_heads, head_dim) <= 0:
            raise ValueError("pool dimensions must be positive")
        self.total_blocks = int(total_blocks)
        self.block_size = int(block_size)
        self.kv_heads = int(kv_heads)
        self.head_dim = int(head_dim)
        self.device = torch.device(device)
        self.free: set[int] = set(range(self.total_blocks))
        self.owners: dict[str, tuple[int, ...]] = {}
        self.owner_tokens: dict[str, int] = {}
        self.refcount = [0] * self.total_blocks
        self.ever_used: set[int] = set()
        self.alloc_count = 0
        self.free_count = 0
        self.reuse_count = 0
        self.events: list[dict[str, object]] = []
        # [physical_page, K/V, kv_head, offset, feature].  Values are float32
        # so the custom kernel has a single auditable input contract.
        self.values = torch.zeros(
            (self.total_blocks, 2, self.kv_heads, self.block_size, self.head_dim),
            dtype=torch.float32,
            device=self.device,
        )

    def required_blocks(self, token_count: int) -> int:
        if int(token_count) <= 0:
            raise ValueError("token_count must be positive")
        return (int(token_count) + self.block_size - 1) // self.block_size

    def _record(self, op: str, owner: str, blocks: Iterable[int], tokens: int) -> None:
        self.events.append(
            {
                "op": op,
                "owner": owner,
                "blocks": list(blocks),
                "tokens": int(tokens),
                "free_blocks": len(self.free),
                "active_blocks": self.total_blocks - len(self.free),
                "refcount_sum": sum(self.refcount),
            }
        )

    def allocate(self, owner: str, token_count: int) -> tuple[int, ...]:
        if owner in self.owners:
            raise ValueError(f"owner exists: {owner}")
        count = self.required_blocks(token_count)
        if len(self.free) < count:
            raise KVAllocationError(
                f"need {count} pages, have {len(self.free)} free pages"
            )
        chosen = tuple(sorted(self.free)[:count])
        reused = any(x in self.ever_used for x in chosen)
        self.free.difference_update(chosen)
        self.owners[owner] = chosen
        self.owner_tokens[owner] = int(token_count)
        for block in chosen:
            self.refcount[block] += 1
            self.ever_used.add(block)
        self.alloc_count += 1
        self.reuse_count += int(reused)
        self._record("alloc", owner, chosen, token_count)
        self.assert_invariants()
        return chosen

    def attach(self, owner: str, blocks: Iterable[int], token_count: int) -> tuple[int, ...]:
        if owner in self.owners:
            raise ValueError(f"owner exists: {owner}")
        chosen = tuple(int(x) for x in blocks)
        if not chosen or len(set(chosen)) != len(chosen):
            raise ValueError("blocks must be non-empty and unique")
        if self.required_blocks(token_count) != len(chosen):
            raise ValueError("token count does not match page count")
        for block in chosen:
            if block < 0 or block >= self.total_blocks or self.refcount[block] <= 0:
                raise ValueError(f"inactive page {block}")
        self.owners[owner] = chosen
        self.owner_tokens[owner] = int(token_count)
        for block in chosen:
            self.refcount[block] += 1
        self._record("attach", owner, chosen, token_count)
        self.assert_invariants()
        return chosen

    def release(self, owner: str) -> tuple[int, ...]:
        if owner not in self.owners:
            raise KeyError(owner)
        chosen = self.owners.pop(owner)
        tokens = self.owner_tokens.pop(owner)
        for block in chosen:
            self.refcount[block] -= 1
            if self.refcount[block] == 0:
                self.free.add(block)
        self.free_count += 1
        self._record("free", owner, chosen, tokens)
        self.assert_invariants()
        return chosen

    def fill(self, blocks: Iterable[int], seed: int) -> None:
        """Write deterministic K/V page contents; this is not model inference."""
        chosen = tuple(int(x) for x in blocks)
        if not chosen:
            return
        n = 2 * self.kv_heads * self.block_size * self.head_dim
        base = torch.arange(n, dtype=torch.float32, device=self.device)
        for i, block in enumerate(chosen):
            page = torch.sin(base * 0.017 + float(seed + i)).reshape(
                2, self.kv_heads, self.block_size, self.head_dim
            )
            self.values[block].copy_(page)

    def metrics(self) -> dict[str, int | float]:
        free = sorted(self.free)
        largest = current = 0
        previous = None
        for block in free:
            current = current + 1 if previous is not None and block == previous + 1 else 1
            largest = max(largest, current)
            previous = block
        active = self.total_blocks - len(free)
        refs = sum(self.owner_tokens.values())
        return {
            "total_blocks": self.total_blocks,
            "block_size": self.block_size,
            "free_blocks": len(free),
            "active_blocks": active,
            "largest_free_run": largest,
            "external_fragmentation": 0.0 if not free else 1.0 - largest / len(free),
            "logical_token_references": refs,
            "physical_capacity_tokens": active * self.block_size,
            "internal_slack_tokens": max(0, active * self.block_size - refs),
            "alloc_count": self.alloc_count,
            "free_count": self.free_count,
            "reuse_count": self.reuse_count,
        }

    def assert_invariants(self) -> None:
        all_pages = set(range(self.total_blocks))
        active = {i for i, r in enumerate(self.refcount) if r > 0}
        if self.free | active != all_pages or self.free & active:
            raise KVInvariantError("free/active partition violated")
        if set(self.owners) != set(self.owner_tokens):
            raise KVInvariantError("owner/token maps disagree")
        expected = [0] * self.total_blocks
        for owner, blocks in self.owners.items():
            tokens = self.owner_tokens[owner]
            if self.required_blocks(tokens) != len(blocks):
                raise KVInvariantError(f"page count mismatch for {owner}")
            if len(set(blocks)) != len(blocks):
                raise KVInvariantError(f"duplicate page in {owner}")
            for block in blocks:
                if block in self.free or block < 0 or block >= self.total_blocks:
                    raise KVInvariantError(f"owner {owner} references free page {block}")
                expected[block] += 1
        if expected != self.refcount:
            raise KVInvariantError("reference counts disagree with owners")


class PrefixCache:
    """Bounded LRU of estimated prefix page sets."""

    def __init__(self, pool: BlockPool, capacity: int = 8) -> None:
        self.pool = pool
        self.capacity = int(capacity)
        self.entries: OrderedDict[str, PrefixEntry] = OrderedDict()
        self.lookups = self.hits = self.misses = self.evictions = 0
        self._clock = 0

    def key_for(self, tokens: Iterable[int]) -> str:
        data = b",".join(str(int(x)).encode() for x in tokens)
        return hashlib.sha256(data).hexdigest()[:24]

    def lookup(self, key: str, token_count: int) -> PrefixEntry | None:
        self.lookups += 1
        self._clock += 1
        entry = self.entries.get(key)
        if entry is None or entry.token_count != int(token_count):
            self.misses += 1
            return None
        self.entries.move_to_end(key)
        entry.hits += 1
        entry.last_access = self._clock
        self.hits += 1
        return entry

    def put(self, key: str, token_count: int, blocks: Iterable[int]) -> None:
        chosen = tuple(int(x) for x in blocks)
        if not chosen or key in self.entries:
            return
        owner = f"__prefix_cache__:{key}"
        self.pool.attach(owner, chosen, int(token_count))
        self._clock += 1
        self.entries[key] = PrefixEntry(key, int(token_count), chosen, owner, 0, self._clock)
        while len(self.entries) > self.capacity:
            old_key, old = self.entries.popitem(last=False)
            self.pool.release(old.cache_owner)
            self.evictions += 1

    def assert_invariants(self) -> None:
        for key, entry in self.entries.items():
            if key != entry.key or entry.cache_owner not in self.pool.owners:
                raise KVInvariantError("prefix entry owner missing")
            if self.pool.owners[entry.cache_owner] != entry.blocks:
                raise KVInvariantError("prefix entry pages disagree")
        self.pool.assert_invariants()

    def metrics(self) -> dict[str, int]:
        return {
            "lookups": self.lookups,
            "hits": self.hits,
            "misses": self.misses,
            "evictions": self.evictions,
            "entries": len(self.entries),
        }


class KVManager:
    """Request-facing page manager used by the mini runtime."""

    def __init__(self, **kwargs) -> None:
        prefix_capacity = int(kwargs.pop("prefix_capacity", 8))
        self.pool = BlockPool(**kwargs)
        self.prefix = PrefixCache(self.pool, capacity=prefix_capacity)
        self.allocations: dict[str, Allocation] = {}
        self.prefix_hits = self.prefix_misses = 0

    def begin_request(
        self,
        request_id: str,
        prompt_tokens: int,
        prefix_tokens: int,
        prefix_key: str,
    ) -> Allocation:
        if request_id in self.allocations:
            raise ValueError(f"request exists: {request_id}")
        prompt_tokens = int(prompt_tokens)
        prefix_tokens = int(prefix_tokens)
        if prompt_tokens <= 0 or prefix_tokens < 0 or prefix_tokens > prompt_tokens:
            raise ValueError("invalid prompt/prefix lengths")
        cacheable = prefix_tokens > 0 and prefix_tokens % self.pool.block_size == 0
        entry = self.prefix.lookup(prefix_key, prefix_tokens) if cacheable else None
        owners: list[str] = []
        blocks: list[int] = []
        if entry is not None:
            self.prefix_hits += 1
            pre_owner = f"{request_id}:prefix"
            self.pool.attach(pre_owner, entry.blocks, prefix_tokens)
            owners.append(pre_owner)
            blocks.extend(entry.blocks)
            suffix = prompt_tokens - prefix_tokens
            if suffix:
                suffix_owner = f"{request_id}:suffix"
                suffix_blocks = self.pool.allocate(suffix_owner, suffix)
                self.pool.fill(suffix_blocks, sum(ord(c) for c in request_id) + 11)
                owners.append(suffix_owner)
                blocks.extend(suffix_blocks)
        else:
            if cacheable:
                self.prefix_misses += 1
            main_owner = f"{request_id}:prompt"
            prompt_blocks = self.pool.allocate(main_owner, prompt_tokens)
            self.pool.fill(prompt_blocks, sum(ord(c) for c in request_id) + 7)
            owners.append(main_owner)
            blocks.extend(prompt_blocks)
            if cacheable:
                prefix_count = self.pool.required_blocks(prefix_tokens)
                self.prefix.put(prefix_key, prefix_tokens, prompt_blocks[:prefix_count])
        allocation = Allocation(request_id, tuple(blocks), prompt_tokens, entry is not None, tuple(owners))
        self.allocations[request_id] = allocation
        self.assert_invariants()
        return allocation

    def release_request(self, request_id: str) -> None:
        allocation = self.allocations.pop(request_id)
        for owner in allocation.owners:
            self.pool.release(owner)
        self.assert_invariants()

    def assert_invariants(self) -> None:
        self.prefix.assert_invariants()
        for request_id, allocation in self.allocations.items():
            observed: list[int] = []
            for owner in allocation.owners:
                observed.extend(self.pool.owners[owner])
            if tuple(observed) != allocation.blocks:
                raise KVInvariantError(f"request block table mismatch: {request_id}")

    def stats(self) -> dict[str, object]:
        return {
            "pool": self.pool.metrics(),
            "prefix": self.prefix.metrics(),
            "prefix_hits": self.prefix_hits,
            "prefix_misses": self.prefix_misses,
            "active_requests": len(self.allocations),
            "events": len(self.pool.events),
        }