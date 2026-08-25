#!/usr/bin/env python3
"""H100 benchmark for cache capture, replay, shape sensitivity, and hit rate."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
import statistics
import time
from typing import Dict, List, Tuple

import torch

from dynamic_graph_cache import DynamicCUDAGraphCache, ShapeKey, eager_attention


def sync(device: torch.device) -> None:
    torch.cuda.synchronize(device)


def make_inputs(spec, device, seed):
    batch, seq, qh, kvh, dim, dtype = spec
    torch.manual_seed(seed)
    q = torch.randn((batch, qh, dim), device=device, dtype=dtype)
    k = torch.randn((batch, kvh, seq, dim), device=device, dtype=dtype)
    v = torch.randn((batch, kvh, seq, dim), device=device, dtype=dtype)
    return ShapeKey.from_tensors(q, k, v), q, k, v


def timed(fn, device):
    sync(device)
    start = time.perf_counter()
    out = fn()
    sync(device)
    return out, (time.perf_counter() - start) * 1000.0


def median(values):
    return float(statistics.median(values))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-path", required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    device = torch.device("cuda", torch.cuda.current_device())
    torch.cuda.set_device(device)
    device_name = torch.cuda.get_device_name(device)

    specs = [
        (1, 64, 4, 2, 64, torch.float16),
        (1, 128, 4, 2, 64, torch.float16),
        (2, 128, 4, 2, 64, torch.float16),
        (4, 256, 4, 2, 64, torch.float16),
    ]
    inputs = [make_inputs(spec, device, 300 + i) for i, spec in enumerate(specs)]
    supported = {item[0] for item in inputs}

    shape_rows: List[Dict[str, object]] = []
    for spec, (key, q, k, v) in zip(specs, inputs):
        # Eager timing includes the same explicit synchronization as graph
        # timing; it is a runtime microbenchmark, not a serving claim.
        for _ in range(2):
            eager_attention(q, k, v)
        sync(device)
        eager_times = [timed(lambda: eager_attention(q, k, v), device)[1] for _ in range(5)]
        eager_out = eager_attention(q, k, v)
        sync(device)

        cache = DynamicCUDAGraphCache(
            capacity=len(specs), supported_keys=supported, device=device
        )
        miss_out, miss_ms = timed(lambda: cache.run(key, q, k, v), device)
        hit_times = [
            timed(lambda: cache.run(key, q, k, v), device)[1] for _ in range(7)
        ]
        graph_out = cache.run(key, q, k, v)
        sync(device)
        torch.testing.assert_close(graph_out, eager_out, atol=4e-2, rtol=4e-2)
        stats = cache.stats()
        shape_rows.append(
            {
                "batch": spec[0],
                "seq_len": spec[1],
                "q_heads": spec[2],
                "kv_heads": spec[3],
                "head_dim": spec[4],
                "dtype": str(spec[5]).split(".")[-1],
                "key": key.as_dict(),
                "eager_median_ms": median(eager_times),
                "capture_ms": cache.entry_capture_ms(key),
                "miss_wall_ms": miss_ms,
                "hit_replay_median_ms": median(hit_times),
                "hit_replay_samples_ms": hit_times,
                "output_max_abs_error": float((miss_out.float() - eager_out.float()).abs().max().item()),
                "cache_stats": stats,
            }
        )
        cache.clear()

    # Cold-to-warm hit-rate sensitivity for a deterministic shape sequence.
    sequence = [0, 1, 0, 2, 1, 0, 3, 2, 1, 3, 0, 2]
    hit_rate_rows: List[Dict[str, object]] = []
    for capacity in (1, 2, 4):
        cache = DynamicCUDAGraphCache(
            capacity=capacity, supported_keys=supported, device=device
        )
        for index in sequence:
            key, q, k, v = inputs[index]
            cache.run(key, q, k, v)
        sync(device)
        stats = cache.stats()
        requests = int(stats["requests"])
        hits = int(stats["hits"])
        hit_rate_rows.append(
            {
                "capacity": capacity,
                "requests": requests,
                "hits": hits,
                "misses": int(stats["misses"]),
                "captures": int(stats["captures"]),
                "evictions": int(stats["evictions"]),
                "hit_rate": hits / requests if requests else 0.0,
            }
        )
        cache.clear()

    result = {
        "status": "VALID",
        "classification": "EXPLORATORY",
        "experiment": "benchmark",
        "host": platform.node(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "logical_device": device.index,
        "device_name": device_name,
        "measurement_contract": {
            "timing": "host perf_counter with torch.cuda.synchronize before and after each call",
            "eager": "eager_attention after two warmups",
            "graph_miss": "capture plus first replay",
            "graph_hit": "static input copies, replay, and output clone",
            "sequence": sequence,
            "note": "microbenchmark only; no serving-level extrapolation",
        },
        "shape_rows": shape_rows,
        "hit_rate_rows": hit_rate_rows,
        "timestamp_unix": time.time(),
    }
    path = Path(args.result_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
