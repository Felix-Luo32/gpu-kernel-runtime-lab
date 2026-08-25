#!/usr/bin/env python3
"""CPU component invariants; no GPU result is inferred from these tests."""
from __future__ import annotations
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mini_runtime.kv_manager import BlockPool, KVAllocationError, KVManager
from mini_runtime.scheduler import AdmissionBatchScheduler, RequestSpec


def check(name, fn):
    try:
        fn()
        return {"name": name, "status": "PASS"}
    except Exception as exc:
        return {"name": name, "status": "FAIL", "error": repr(exc)}


def block_invariants():
    p = BlockPool(total_blocks=8, block_size=4, kv_heads=1, head_dim=2)
    before = (set(p.free), dict(p.owners), list(p.refcount))
    try:
        p.allocate("too-big", 40)
    except KVAllocationError:
        pass
    else:
        raise AssertionError("OOM did not raise")
    assert before == (p.free, p.owners, p.refcount)
    a = p.allocate("a", 5)
    p.attach("b", a, 5)
    assert p.refcount[a[0]] == 2 and p.metrics()["active_blocks"] == 2
    p.release("a")
    assert p.refcount[a[0]] == 1 and a[0] not in p.free
    p.release("b")
    assert p.metrics()["free_blocks"] == 8
    p.assert_invariants()


def prefix_lru():
    m = KVManager(total_blocks=16, block_size=4, kv_heads=1, head_dim=2, prefix_capacity=1)
    a = m.begin_request("a", 8, 4, "p0")
    m.release_request("a")
    b = m.begin_request("b", 8, 4, "p0")
    assert b.prefix_hit
    m.release_request("b")
    c = m.begin_request("c", 8, 4, "p1")
    m.release_request("c")
    assert m.prefix.evictions == 1
    m.assert_invariants()


def scheduler_admission():
    s = AdmissionBatchScheduler(max_batch_size=2, max_batch_tokens=24, max_queue=4)
    for i, n in enumerate((8, 16, 40)):
        s.submit(RequestSpec(f"r{i}", n, 2))
    b = s.next_batch(free_blocks=4, block_size=8)
    assert b is not None and len(b.requests) == 2
    assert b.estimated_kv_blocks == 3
    assert s.pending and s.pending[0].request_id == "r2"
    s.next_batch(free_blocks=1, block_size=8)
    assert s.rejected == 1


def main():
    checks = [
        check("block_pool_partition_refcount_transaction", block_invariants),
        check("prefix_cache_hit_lru_eviction", prefix_lru),
        check("scheduler_queue_kv_length_admission", scheduler_admission),
    ]
    payload = {"status": "VALID" if all(x["status"] == "PASS" for x in checks) else "INVALID", "checks": checks}
    print(json.dumps(payload, indent=2))
    raise SystemExit(0 if payload["status"] == "VALID" else 1)


if __name__ == "__main__":
    main()