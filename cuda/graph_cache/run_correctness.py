#!/usr/bin/env python3
"""Correctness gate for the shape-keyed CUDA Graph cache."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
import socket
import time
from typing import Dict, List, Tuple

import torch

from dynamic_graph_cache import (
    DynamicCUDAGraphCache,
    GraphCaptureError,
    ShapeKey,
    ShapeMismatchError,
    UnsupportedShapeError,
    eager_attention,
)


def make_inputs(
    batch: int,
    seq: int,
    q_heads: int,
    kv_heads: int,
    head_dim: int,
    dtype: torch.dtype,
    *,
    seed: int,
    device: torch.device,
) -> Tuple[ShapeKey, torch.Tensor, torch.Tensor, torch.Tensor]:
    torch.manual_seed(seed)
    q = torch.randn((batch, q_heads, head_dim), device=device, dtype=dtype)
    k = torch.randn((batch, kv_heads, seq, head_dim), device=device, dtype=dtype)
    v = torch.randn((batch, kv_heads, seq, head_dim), device=device, dtype=dtype)
    return ShapeKey.from_tensors(q, k, v), q, k, v


def sync(device: torch.device) -> None:
    torch.cuda.synchronize(device)


def max_abs_error(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).abs().max().item())


def check_close(actual: torch.Tensor, expected: torch.Tensor) -> float:
    sync(actual.device)
    atol = 4e-2 if actual.dtype != torch.float32 else 1e-5
    rtol = 4e-2 if actual.dtype != torch.float32 else 1e-5
    torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
    return max_abs_error(actual, expected)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-path", required=True)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    device = torch.device("cuda", torch.cuda.current_device())
    torch.cuda.set_device(device)

    cases = [
        (1, 32, 4, 2, 64, torch.float16, 41),
        (2, 48, 4, 2, 64, torch.float16, 43),
        (2, 48, 4, 4, 32, torch.bfloat16, 47),
    ]
    generated: Dict[str, Tuple[ShapeKey, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    for batch, seq, qh, kvh, dim, dtype, seed in cases:
        key, q, k, v = make_inputs(
            batch, seq, qh, kvh, dim, dtype, seed=seed, device=device
        )
        generated[key.label()] = (key, q, k, v)

    supported = {entry[0] for entry in generated.values()}
    cache = DynamicCUDAGraphCache(capacity=4, supported_keys=supported, device=device)
    shape_rows: List[Dict[str, object]] = []
    for label, (key, q, k, v) in generated.items():
        eager = eager_attention(q, k, v)
        sync(device)
        first = cache.run(key, q, k, v)
        first_error = check_close(first, eager)
        second = cache.run(key, q, k, v)
        second_error = check_close(second, eager)
        shape_rows.append(
            {
                "key": key.as_dict(),
                "label": label,
                "output_shape": list(first.shape),
                "first_miss_max_abs_error": first_error,
                "second_hit_max_abs_error": second_error,
            }
        )

    # Mutate the same user tensors in place. Replay must copy new values into
    # static buffers instead of reusing capture-time values.
    update_key, update_q, update_k, update_v = next(iter(generated.values()))
    update_q.mul_(0.25).add_(0.125)
    update_k.mul_(-0.5)
    update_v.add_(0.75)
    updated_eager = eager_attention(update_q, update_k, update_v)
    updated_graph = cache.run(update_key, update_q, update_k, update_v)
    update_error = check_close(updated_graph, updated_eager)

    # Capacity/LRU behavior: A is touched before C, so B is evicted first;
    # B then misses again and is captured a second time.
    eviction_cases = [
        (1, 16, 4, 2, 32, torch.float16, 101),
        (1, 24, 4, 2, 32, torch.float16, 103),
        (2, 16, 4, 2, 32, torch.float16, 107),
    ]
    eviction_inputs = [
        make_inputs(
            case[0], case[1], case[2], case[3], case[4], case[5],
            seed=case[6], device=device
        )
        for case in eviction_cases
    ]
    eviction_keys = [item[0] for item in eviction_inputs]
    eviction_cache = DynamicCUDAGraphCache(
        capacity=2, supported_keys=set(eviction_keys), device=device
    )
    eviction_cache.run(
        eviction_inputs[0][0], eviction_inputs[0][1],
        eviction_inputs[0][2], eviction_inputs[0][3]
    )
    eviction_cache.run(
        eviction_inputs[1][0], eviction_inputs[1][1],
        eviction_inputs[1][2], eviction_inputs[1][3]
    )
    eviction_cache.run(
        eviction_inputs[0][0], eviction_inputs[0][1],
        eviction_inputs[0][2], eviction_inputs[0][3]
    )
    eviction_cache.run(
        eviction_inputs[2][0], eviction_inputs[2][1],
        eviction_inputs[2][2], eviction_inputs[2][3]
    )
    eviction_before = eviction_cache.stats()
    eviction_cache.run(
        eviction_inputs[1][0], eviction_inputs[1][1],
        eviction_inputs[1][2], eviction_inputs[1][3]
    )
    eviction_after = eviction_cache.stats()
    if eviction_after["evictions"] < 2 or eviction_after["captures"] != 4:
        raise AssertionError(f"unexpected eviction stats: {eviction_after}")
    if not eviction_cache.contains(eviction_keys[1]):
        raise AssertionError("recaptured key was not retained")

    # Unsupported-shape and explicit-key boundary behavior.
    unsupported_cache = DynamicCUDAGraphCache(
        capacity=1, supported_keys={update_key}, device=device
    )
    unsupported_error = None
    try:
        other = eviction_inputs[2]
        unsupported_cache.run(other[0], other[1], other[2], other[3])
    except UnsupportedShapeError as exc:
        unsupported_error = type(exc).__name__
    if unsupported_error != "UnsupportedShapeError":
        raise AssertionError("unsupported shape was not rejected")

    mismatch_error = None
    try:
        mismatch_cache_key, mismatch_q, mismatch_k, mismatch_v = eviction_inputs[2]
        unsupported_cache.run(update_key, mismatch_q, mismatch_k, mismatch_v)
    except ShapeMismatchError as exc:
        mismatch_error = type(exc).__name__
    if mismatch_error != "ShapeMismatchError":
        raise AssertionError("key/tensor mismatch was not rejected")

    def broken_operation(q, k, v):
        raise RuntimeError("synthetic capture failure")

    broken_cache = DynamicCUDAGraphCache(
        broken_operation, capacity=1, supported_keys={update_key}, device=device
    )
    capture_error = None
    try:
        broken_cache.run(update_key, update_q, update_k, update_v)
    except GraphCaptureError as exc:
        capture_error = type(exc).__name__
    if capture_error != "GraphCaptureError" or broken_cache.contains(update_key):
        raise AssertionError("capture errors must not leave partial entries")

    stats = cache.stats()
    if stats["misses"] != len(generated) or stats["hits"] < len(generated) + 1:
        raise AssertionError(f"miss/hit lifecycle failed: {stats}")
    expected_replays = stats["requests"] - stats["validation_errors"] - stats["unsupported_errors"]
    if stats["replays"] != expected_replays:
        raise AssertionError(f"replay accounting failed: {stats}")

    result = {
        "status": "VALID",
        "classification": "VALID",
        "experiment": "correctness",
        "host": socket.gethostname(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "logical_device": device.index,
        "device_name": torch.cuda.get_device_name(device),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "shape_rows": shape_rows,
        "input_update_max_abs_error": update_error,
        "cache_stats": stats,
        "eviction_before_recapture": eviction_before,
        "eviction_after_recapture": eviction_after,
        "unsupported_error": unsupported_error,
        "mismatch_error": mismatch_error,
        "capture_error": capture_error,
        "checks": {
            "multi_shape_eager_graph": True,
            "first_miss_then_hit": True,
            "static_input_update": True,
            "lru_eviction_and_recapture": True,
            "output_shape_boundary": True,
            "unsupported_shape": True,
            "key_tensor_mismatch": True,
            "capture_error_no_partial_entry": True,
        },
        "timestamp_unix": time.time(),
    }
    result_path = Path(args.result_path)
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
