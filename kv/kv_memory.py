"""Original deterministic KV-memory primitives for Phase 3.

This module models a block-oriented KV allocator without importing or mirroring
any serving framework.  The state is deliberately explicit: physical blocks,
owner references, cache ownership, and free-block geometry can all be audited.
It is a CPU model; it does not allocate CUDA memory and never reports GPU
throughput.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from hashlib import sha256
from typing import Iterable, Mapping, Sequence


class AllocationError(RuntimeError):
    """Raised when a request cannot be satisfied without changing state."""


class InvariantError(AssertionError):
    """Raised when an allocator invariant is violated."""


@dataclass(frozen=True)
class Allocation:
    owner: str
    token_count: int
    blocks: tuple[int, ...]


@dataclass
class PrefixEntry:
    key: str
    token_count: int
    blocks: tuple[int, ...]
    cache_owner: str
    created_event: int
    last_access_event: int
    hits: int = 0


class BlockPool:
    """A deterministic block pool with reference-counted ownership.

    The pool owns a fixed set of physical block IDs.  An owner may hold a set
    of blocks; multiple owners can share a block through ``share`` or
    ``attach``.  A block returns to the free set only after its final owner is
    released.  This makes prefix-cache sharing observable and auditable.
    """

    def __init__(self, total_blocks: int, tokens_per_block: int = 16) -> None:
        if total_blocks <= 0:
            raise ValueError("total_blocks must be positive")
        if tokens_per_block <= 0:
            raise ValueError("tokens_per_block must be positive")
        self.total_blocks = int(total_blocks)
        self.tokens_per_block = int(tokens_per_block)
        self._free: set[int] = set(range(self.total_blocks))
        self._owners: dict[str, tuple[int, ...]] = {}
        self._owner_tokens: dict[str, int] = {}
        self._refcount: list[int] = [0] * self.total_blocks
        self._ever_used: set[int] = set()
        self._reuse_count = 0
        self._event_index = 0
        self._events: list[dict[str, object]] = []

    def _required_blocks(self, token_count: int) -> int:
        if token_count <= 0:
            raise ValueError("token_count must be positive")
        return (int(token_count) + self.tokens_per_block - 1) // self.tokens_per_block

    def _pick_free(self, count: int) -> tuple[int, ...]:
        # Lowest-ID selection is deterministic and intentionally simple.  The
        # fragmentation experiment measures the holes produced by this policy.
        if len(self._free) < count:
            raise AllocationError(
                f"need {count} blocks, only {len(self._free)} free"
            )
        return tuple(sorted(self._free)[:count])

    def _record(
        self,
        operation: str,
        owner: str,
        blocks: Sequence[int],
        token_count: int,
        *,
        reused: bool = False,
    ) -> None:
        self._event_index += 1
        self._events.append(
            {
                "event": self._event_index,
                "operation": operation,
                "owner": owner,
                "blocks": list(blocks),
                "token_count": int(token_count),
                "reused": bool(reused),
                "free_blocks": len(self._free),
                "active_blocks": self.total_blocks - len(self._free),
                "refcount_sum": sum(self._refcount),
            }
        )

    def allocate(self, owner: str, token_count: int) -> Allocation:
        """Allocate fresh physical blocks for ``owner`` transactionally."""
        if owner in self._owners:
            raise ValueError(f"owner already exists: {owner}")
        count = self._required_blocks(token_count)
        blocks = self._pick_free(count)  # may raise before mutating state
        reused = any(block in self._ever_used for block in blocks)
        self._free.difference_update(blocks)
        self._owners[owner] = blocks
        self._owner_tokens[owner] = int(token_count)
        for block in blocks:
            self._refcount[block] += 1
            self._ever_used.add(block)
        if reused:
            self._reuse_count += 1
        self._record("allocate", owner, blocks, token_count, reused=reused)
        self.assert_invariants()
        return Allocation(owner, int(token_count), blocks)

    def attach(
        self,
        owner: str,
        blocks: Iterable[int],
        token_count: int | None = None,
    ) -> Allocation:
        """Attach an existing block set to a new owner."""
        if owner in self._owners:
            raise ValueError(f"owner already exists: {owner}")
        block_tuple = tuple(int(block) for block in blocks)
        if not block_tuple or len(set(block_tuple)) != len(block_tuple):
            raise ValueError("blocks must be a non-empty unique sequence")
        for block in block_tuple:
            if block < 0 or block >= self.total_blocks:
                raise ValueError(f"invalid block id: {block}")
            if self._refcount[block] <= 0 or block in self._free:
                raise ValueError(f"block {block} is not active")
        effective_tokens = (
            int(token_count)
            if token_count is not None
            else len(block_tuple) * self.tokens_per_block
        )
        if effective_tokens <= 0 or self._required_blocks(effective_tokens) != len(block_tuple):
            raise ValueError("token_count does not match block count")
        self._owners[owner] = block_tuple
        self._owner_tokens[owner] = effective_tokens
        for block in block_tuple:
            self._refcount[block] += 1
        self._record("attach", owner, block_tuple, effective_tokens, reused=True)
        self.assert_invariants()
        return Allocation(owner, effective_tokens, block_tuple)

    def share(self, source_owner: str, target_owner: str) -> Allocation:
        """Create a second owner for the source owner's blocks."""
        if source_owner not in self._owners:
            raise KeyError(f"unknown source owner: {source_owner}")
        allocation = self._owners[source_owner]
        return self.attach(target_owner, allocation, self._owner_tokens[source_owner])

    def release(self, owner: str) -> Allocation:
        """Release one owner and return its former allocation."""
        if owner not in self._owners:
            raise KeyError(f"unknown owner: {owner}")
        blocks = self._owners.pop(owner)
        token_count = self._owner_tokens.pop(owner)
        for block in blocks:
            self._refcount[block] -= 1
            if self._refcount[block] == 0:
                self._free.add(block)
        self._record("free", owner, blocks, token_count)
        self.assert_invariants()
        return Allocation(owner, token_count, blocks)

    def block_table(self, owner: str) -> tuple[int, ...]:
        if owner not in self._owners:
            raise KeyError(f"unknown owner: {owner}")
        return self._owners[owner]

    def allocation(self, owner: str) -> Allocation:
        return Allocation(owner, self._owner_tokens[owner], self._owners[owner])

    def has_owner(self, owner: str) -> bool:
        return owner in self._owners

    @property
    def free_blocks(self) -> tuple[int, ...]:
        return tuple(sorted(self._free))

    @property
    def active_blocks(self) -> tuple[int, ...]:
        return tuple(block for block in range(self.total_blocks) if block not in self._free)

    @property
    def reuse_count(self) -> int:
        return self._reuse_count

    @property
    def events(self) -> tuple[Mapping[str, object], ...]:
        return tuple(self._events)

    @property
    def owner_count(self) -> int:
        return len(self._owners)

    def metrics(self) -> dict[str, float | int]:
        free = sorted(self._free)
        largest_run = 0
        current_run = 0
        previous = None
        for block in free:
            if previous is not None and block == previous + 1:
                current_run += 1
            else:
                current_run = 1
            largest_run = max(largest_run, current_run)
            previous = block
        free_count = len(free)
        active_count = self.total_blocks - free_count
        allocated_tokens = sum(self._owner_tokens.values())
        capacity_tokens = active_count * self.tokens_per_block
        return {
            "total_blocks": self.total_blocks,
            "tokens_per_block": self.tokens_per_block,
            "free_blocks": free_count,
            "active_blocks": active_count,
            "largest_free_run": largest_run,
            "external_fragmentation": (
                0.0 if free_count == 0 else 1.0 - (largest_run / free_count)
            ),
            "owner_count": len(self._owners),
            "allocated_token_references": allocated_tokens,
            "allocated_capacity_tokens": capacity_tokens,
            "internal_slack_tokens": max(0, capacity_tokens - allocated_tokens),
            "reuse_count": self._reuse_count,
        }

    def assert_invariants(self) -> None:
        all_blocks = set(range(self.total_blocks))
        if self._free | set(self.active_blocks) != all_blocks:
            raise InvariantError("free/active block partition is incomplete")
        if self._free & set(self.active_blocks):
            raise InvariantError("free/active block partition overlaps")
        seen: set[int] = set()
        expected_refs = [0] * self.total_blocks
        if set(self._owners) != set(self._owner_tokens):
            raise InvariantError("owner/token maps disagree")
        for owner, blocks in self._owners.items():
            if not blocks or len(set(blocks)) != len(blocks):
                raise InvariantError(f"owner {owner} has duplicate/empty blocks")
            token_count = self._owner_tokens[owner]
            if self._required_blocks(token_count) != len(blocks):
                raise InvariantError(f"owner {owner} token/block mismatch")
            for block in blocks:
                if block in self._free:
                    raise InvariantError(f"owner {owner} references free block {block}")
                if block in seen:
                    # Sharing is represented by reference counts, not duplicate
                    # entries within a single owner's table.
                    pass
                seen.add(block)
                expected_refs[block] += 1
        if expected_refs != self._refcount:
            raise InvariantError(
                f"reference mismatch: expected={expected_refs} actual={self._refcount}"
            )
        for block, refs in enumerate(self._refcount):
            if refs == 0 and block not in self._free:
                raise InvariantError(f"unreferenced block {block} is not free")
            if refs > 0 and block in self._free:
                raise InvariantError(f"referenced block {block} is free")


class PrefixCache:
    """LRU prefix cache that shares pool blocks through explicit owners."""

    def __init__(self, pool: BlockPool, max_entries: int = 64) -> None:
        if max_entries <= 0:
            raise ValueError("max_entries must be positive")
        self.pool = pool
        self.max_entries = int(max_entries)
        self._entries: OrderedDict[str, PrefixEntry] = OrderedDict()
        self._event_index = 0
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    @staticmethod
    def key(tokens: Sequence[int]) -> str:
        values = tuple(int(token) for token in tokens)
        encoded = len(values).to_bytes(8, "little") + b"".join(
            value.to_bytes(8, "little", signed=True) for value in values
        )
        return sha256(encoded).hexdigest()

    def lookup(self, tokens: Sequence[int]) -> PrefixEntry | None:
        key = self.key(tokens)
        entry = self._entries.get(key)
        if entry is None or entry.token_count != len(tokens):
            self.misses += 1
            return None
        self.hits += 1
        self._event_index += 1
        entry.hits += 1
        entry.last_access_event = self._event_index
        self._entries.move_to_end(key)
        return entry

    def acquire(self, tokens: Sequence[int], owner: str) -> PrefixEntry | None:
        """Lookup and attach cached blocks to ``owner`` on a hit."""
        entry = self.lookup(tokens)
        if entry is None:
            return None
        self.pool.attach(owner, entry.blocks, entry.token_count)
        return entry

    def put(self, tokens: Sequence[int], source_owner: str) -> PrefixEntry:
        values = tuple(int(token) for token in tokens)
        if not values:
            raise ValueError("cannot cache an empty prefix")
        key = self.key(values)
        existing = self._entries.get(key)
        if existing is not None:
            if existing.token_count != len(values):
                raise InvariantError("hash collision with different prefix length")
            self._entries.move_to_end(key)
            return existing
        cache_owner = f"cache:{key}"
        self.pool.share(source_owner, cache_owner)
        self._event_index += 1
        entry = PrefixEntry(
            key=key,
            token_count=len(values),
            blocks=self.pool.block_table(cache_owner),
            cache_owner=cache_owner,
            created_event=self._event_index,
            last_access_event=self._event_index,
        )
        self._entries[key] = entry
        while len(self._entries) > self.max_entries:
            _old_key, old_entry = self._entries.popitem(last=False)
            self.pool.release(old_entry.cache_owner)
            self.evictions += 1
        self.pool.assert_invariants()
        return entry

    def drop(self, tokens: Sequence[int]) -> bool:
        key = self.key(tokens)
        entry = self._entries.pop(key, None)
        if entry is None:
            return False
        self.pool.release(entry.cache_owner)
        self.pool.assert_invariants()
        return True

    def clear(self) -> None:
        for entry in tuple(self._entries.values()):
            self.pool.release(entry.cache_owner)
        self._entries.clear()
        self.pool.assert_invariants()

    def entries(self) -> tuple[PrefixEntry, ...]:
        return tuple(self._entries.values())

    def stats(self) -> dict[str, int | float]:
        total = self.hits + self.misses
        return {
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": 0.0 if total == 0 else self.hits / total,
            "entries": len(self._entries),
            "evictions": self.evictions,
        }

    def assert_invariants(self) -> None:
        for key, entry in self._entries.items():
            if key != entry.key:
                raise InvariantError("cache dictionary key mismatch")
            if not self.pool.has_owner(entry.cache_owner):
                raise InvariantError("cache entry owner is missing from pool")
            if self.pool.block_table(entry.cache_owner) != entry.blocks:
                raise InvariantError("cache entry block table mismatch")
            if self.pool._required_blocks(entry.token_count) != len(entry.blocks):
                raise InvariantError("cache entry token/block mismatch")


def summarize_events(events: Iterable[Mapping[str, object]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for event in events:
        operation = str(event["operation"])
        counts[operation] = counts.get(operation, 0) + 1
        if bool(event.get("reused", False)):
            counts["reuse"] = counts.get("reuse", 0) + 1
    return counts