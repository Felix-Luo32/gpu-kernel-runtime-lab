#!/usr/bin/env python3
"""Minimal original Triton FlashAttention prototype and experiment driver.

The kernel uses a causal/non-causal online softmax across BLOCK_N key tiles.
It intentionally keeps the implementation small and explicit for lab use.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import socket
import sys
import time
from pathlib import Path
from typing import Any, Dict

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _flash_attention_fwd(
    q_ptr,
    k_ptr,
    v_ptr,
    o_ptr,
    stride_qb,
    stride_qh,
    stride_qm,
    stride_qd,
    stride_kb,
    stride_kh,
    stride_km,
    stride_kd,
    stride_vb,
    stride_vh,
    stride_vm,
    stride_vd,
    stride_ob,
    stride_oh,
    stride_om,
    stride_od,
    H,
    N_CTX,
    sm_scale,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    CAUSAL: tl.constexpr,
):
    """Forward attention with online softmax recurrence.

    For each query tile, m_i/l_i/acc are updated for every key tile:
      m_new = max(m_old, rowmax(scores))
      p = exp(scores - m_new)
      l_new = l_old * exp(m_old - m_new) + rowsum(p)
      acc_new = acc_old * exp(m_old - m_new) + p @ V
    """
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    batch = pid_bh // H
    head = pid_bh - batch * H

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n0 = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, BLOCK_D)
    q_valid = offs_m < N_CTX

    q_base = q_ptr + batch * stride_qb + head * stride_qh
    k_base = k_ptr + batch * stride_kb + head * stride_kh
    v_base = v_ptr + batch * stride_vb + head * stride_vh
    o_base = o_ptr + batch * stride_ob + head * stride_oh

    q_ptrs = q_base + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd
    q = tl.load(q_ptrs, mask=q_valid[:, None], other=0.0)
    acc = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)
    neg_large = -1.0e6
    # Invalid query rows use a finite neutral m/l pair so empty causal tiles
    # cannot create inf-inf or NaN; their stores remain masked.
    m_i = tl.where(q_valid, neg_large, 0.0)
    l_i = tl.where(q_valid, 0.0, 1.0)

    for start_n in range(0, N_CTX, BLOCK_N):
        offs_n = start_n + offs_n0
        k_valid = offs_n < N_CTX
        mask = q_valid[:, None] & k_valid[None, :]
        if CAUSAL:
            mask = mask & (offs_n[None, :] <= offs_m[:, None])

        k_ptrs = k_base + offs_n[:, None] * stride_km + offs_d[None, :] * stride_kd
        v_ptrs = v_base + offs_n[:, None] * stride_vm + offs_d[None, :] * stride_vd
        k = tl.load(k_ptrs, mask=k_valid[:, None], other=0.0)
        v = tl.load(v_ptrs, mask=k_valid[:, None], other=0.0)
        v = v.to(tl.float32)

        qk = tl.dot(q, tl.trans(k)) * sm_scale
        qk = tl.where(mask, qk, neg_large)
        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.exp(qk - m_ij[:, None])
        alpha = tl.exp(m_i - m_ij)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p, v)
        m_i = m_ij

    out = acc / l_i[:, None]
    o_ptrs = o_base + offs_m[:, None] * stride_om + offs_d[None, :] * stride_od
    tl.store(o_ptrs, out, mask=q_valid[:, None])


def _dtype(name: str) -> torch.dtype:
    if name == "fp16":
        return torch.float16
    if name == "bf16":
        return torch.bfloat16
    if name == "fp32":
        return torch.float32
    raise ValueError(f"unsupported dtype: {name}")


def flash_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, causal: bool) -> torch.Tensor:
    if q.ndim != 4 or q.shape != k.shape or q.shape != v.shape:
        raise ValueError("q, k, v must have identical [B,H,S,D] shapes")
    if not q.is_cuda:
        raise ValueError("Triton kernel requires CUDA tensors")
    if q.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("prototype supports fp16/bf16 CUDA inputs")
    b, h, n_ctx, head_dim = q.shape
    if head_dim not in (64, 128):
        raise ValueError("lab prototype is specialized to head_dim 64 or 128")
    if not (q.is_contiguous() and k.is_contiguous() and v.is_contiguous()):
        raise ValueError("q, k, v must be contiguous")
    o = torch.empty_like(q)
    block_m = 64
    block_n = 64
    grid = (triton.cdiv(n_ctx, block_m), b * h)
    _flash_attention_fwd[grid](
        q, k, v, o,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        o.stride(0), o.stride(1), o.stride(2), o.stride(3),
        h, n_ctx, 1.0 / math.sqrt(head_dim),
        BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_D=head_dim,
        CAUSAL=causal,
        num_warps=4 if head_dim == 64 else 8,
        num_stages=2,
    )
    return o


def explicit_reference(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, causal: bool) -> torch.Tensor:
    """Float32 reference used only for the SDPA oracle at modest sequence length."""
    qf, kf, vf = q.float(), k.float(), v.float()
    scores = torch.matmul(qf, kf.transpose(-2, -1)) * (1.0 / math.sqrt(q.shape[-1]))
    if causal:
        n_ctx = q.shape[-2]
        allowed = torch.ones((n_ctx, n_ctx), device=q.device, dtype=torch.bool).tril()
        scores = scores.masked_fill(~allowed, float("-inf"))
    return torch.matmul(torch.softmax(scores, dim=-1), vf).to(q.dtype)


def sdpa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, causal: bool) -> torch.Tensor:
    return F.scaled_dot_product_attention(q, k, v, is_causal=causal)


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_inputs(batch: int, heads: int, seq: int, head_dim: int, dtype: torch.dtype, device: torch.device, seed: int):
    set_seed(seed)
    q = torch.randn((batch, heads, seq, head_dim), device=device, dtype=dtype)
    k = torch.randn((batch, heads, seq, head_dim), device=device, dtype=dtype)
    v = torch.randn((batch, heads, seq, head_dim), device=device, dtype=dtype)
    return q, k, v


def tolerance(dtype: torch.dtype) -> tuple[float, float]:
    if dtype == torch.float16:
        return 5.0e-3, 5.0e-3
    if dtype == torch.bfloat16:
        return 2.0e-2, 2.0e-2
    return 1.0e-5, 1.0e-5


def compare(a: torch.Tensor, b: torch.Tensor, dtype: torch.dtype) -> Dict[str, Any]:
    atol, rtol = tolerance(dtype)
    delta = (a.float() - b.float()).abs()
    denom = b.float().abs().clamp_min(1.0e-8)
    rel = delta / denom
    max_abs = float(delta.max().item())
    max_rel = float(rel.max().item())
    ok = bool(torch.allclose(a, b, atol=atol, rtol=rtol))
    return {"passed": ok, "atol": atol, "rtol": rtol, "max_abs": max_abs, "max_rel": max_rel}


def device_metadata(device: torch.device) -> Dict[str, Any]:
    idx = int(device.index if device.index is not None else torch.cuda.current_device())
    props = torch.cuda.get_device_properties(idx)
    return {
        "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", "<unset>"),
        "logical_device": idx,
        "device_name": torch.cuda.get_device_name(idx),
        "device_capability": list(torch.cuda.get_device_capability(idx)),
        "total_memory_bytes": int(props.total_memory),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "triton": triton.__version__,
        "python": sys.version,
        "hostname": socket.gethostname(),
    }


def event_timing(fn, warmup: int, reps: int, device: torch.device) -> Dict[str, float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize(device)
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(reps):
        fn()
    end.record()
    end.synchronize()
    total_ms = float(start.elapsed_time(end))
    return {"total_ms": total_ms, "latency_ms": total_ms / reps}


def memory_timing(fn, warmup: int, reps: int, device: torch.device) -> Dict[str, float]:
    torch.cuda.synchronize(device)
    baseline_alloc = int(torch.cuda.memory_allocated(device))
    baseline_reserved = int(torch.cuda.memory_reserved(device))
    torch.cuda.reset_peak_memory_stats(device)
    timing = event_timing(fn, warmup, reps, device)
    peak_alloc = int(torch.cuda.max_memory_allocated(device))
    peak_reserved = int(torch.cuda.max_memory_reserved(device))
    timing.update({
        "baseline_allocated_bytes": baseline_alloc,
        "baseline_reserved_bytes": baseline_reserved,
        "peak_allocated_bytes": peak_alloc,
        "peak_reserved_bytes": peak_reserved,
        "peak_allocated_delta_bytes": peak_alloc - baseline_alloc,
        "peak_reserved_delta_bytes": peak_reserved - baseline_reserved,
    })
    return timing


def run_oracle(args, result_path: Path) -> Dict[str, Any]:
    device = torch.device("cuda:0")
    dtype = _dtype(args.dtype)
    q, k, v = make_inputs(args.batch, args.heads, args.seq, args.head_dim, dtype, device, args.seed)
    with torch.no_grad():
        out_sdpa = sdpa(q, k, v, args.causal)
        out_ref = explicit_reference(q, k, v, args.causal)
    cmp = compare(out_sdpa, out_ref, dtype)
    result = {
        "status": "VALID" if cmp["passed"] else "INVALID",
        "phase": "oracle",
        "config": {"batch": args.batch, "heads": args.heads, "seq": args.seq, "head_dim": args.head_dim, "dtype": args.dtype, "causal": bool(args.causal), "mask": "implicit SDPA causal mask" if args.causal else "none", "seed": args.seed},
        "oracle": "torch.nn.functional.scaled_dot_product_attention",
        "reference": "explicit float32 matmul-softmax-matmul (oracle validation only)",
        "comparison": cmp,
        "device": device_metadata(device),
    }
    result_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    if not cmp["passed"]:
        raise RuntimeError(f"SDPA oracle mismatch: {cmp}")
    return result


def run_correctness(args, result_path: Path) -> Dict[str, Any]:
    device = torch.device("cuda:0")
    dtype = _dtype(args.dtype)
    q, k, v = make_inputs(args.batch, args.heads, args.seq, args.head_dim, dtype, device, args.seed)
    with torch.no_grad():
        out_sdpa = sdpa(q, k, v, args.causal)
        out_triton = flash_attention(q, k, v, args.causal)
    cmp_sdpa = compare(out_triton, out_sdpa, dtype)
    cmp_ref = compare(out_triton, explicit_reference(q, k, v, args.causal), dtype)
    passed = cmp_sdpa["passed"] and cmp_ref["passed"]
    result = {
        "status": "VALID" if passed else "INVALID",
        "phase": "kernel_correctness",
        "config": {"batch": args.batch, "heads": args.heads, "seq": args.seq, "head_dim": args.head_dim, "dtype": args.dtype, "causal": bool(args.causal), "mask": "causal online mask" if args.causal else "none", "seed": args.seed},
        "comparisons": {"triton_vs_sdpa": cmp_sdpa, "triton_vs_explicit_reference": cmp_ref},
        "device": device_metadata(device),
    }
    result_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    if not passed:
        raise RuntimeError(f"kernel correctness mismatch: {result['comparisons']}")
    return result


def run_benchmark(args, result_path: Path) -> Dict[str, Any]:
    device = torch.device("cuda:0")
    dtype = _dtype(args.dtype)
    q, k, v = make_inputs(args.batch, args.heads, args.seq, args.head_dim, dtype, device, args.seed)
    with torch.no_grad():
        # A correctness check is repeated immediately before timing as a guard
        # against accidentally benchmarking an unvalidated kernel binary.
        out_sdpa = sdpa(q, k, v, args.causal)
        out_triton = flash_attention(q, k, v, args.causal)
    cmp = compare(out_triton, out_sdpa, dtype)
    if not cmp["passed"]:
        result = {"status": "INVALID", "phase": "benchmark", "comparison": cmp}
        result_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        raise RuntimeError(f"benchmark gate mismatch: {cmp}")

    # Do not let the correctness guard outputs inflate the benchmark baseline.
    del out_sdpa, out_triton
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    with torch.no_grad():
        def sdpa_fn():
            return sdpa(q, k, v, args.causal)
        def triton_fn():
            return flash_attention(q, k, v, args.causal)
        sdpa_t = memory_timing(sdpa_fn, args.warmup, args.reps, device)
        # Release only the temporary output reference; q/k/v stay resident.
        torch.cuda.synchronize(device)
        triton_t = memory_timing(triton_fn, args.warmup, args.reps, device)
    flops = 4.0 * args.batch * args.heads * args.seq * args.seq * args.head_dim
    for row in (sdpa_t, triton_t):
        row["throughput_tokens_per_s"] = args.batch * args.seq / (row["latency_ms"] / 1000.0)
        row["algorithmic_tflops"] = flops / (row["latency_ms"] / 1000.0) / 1.0e12
    result = {
        "status": "VALID",
        "phase": "benchmark",
        "config": {"batch": args.batch, "heads": args.heads, "seq": args.seq, "head_dim": args.head_dim, "dtype": args.dtype, "causal": bool(args.causal), "mask": "causal online mask" if args.causal else "none", "seed": args.seed, "warmup": args.warmup, "reps": args.reps},
        "comparison_guard": cmp,
        "sdpa": sdpa_t,
        "triton_flash_attention": triton_t,
        "device": device_metadata(device),
        "notes": ["latency is CUDA event elapsed time over reps", "throughput is logical batch-sequence tokens/s", "algorithmic_tflops uses 4*B*H*S*S*D FLOPs"],
    }
    result_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--phase", choices=["oracle", "correctness", "benchmark"], required=True)
    p.add_argument("--seq", type=int, required=True)
    p.add_argument("--head-dim", type=int, required=True)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--dtype", default="fp16", choices=["fp16", "bf16", "fp32"])
    p.add_argument("--causal", type=int, choices=[0, 1], default=1)
    p.add_argument("--seed", type=int, default=20260820)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--reps", type=int, default=30)
    p.add_argument("--result-path", type=Path, required=True)
    args = p.parse_args()
    args.causal = bool(args.causal)
    args.result_path.parent.mkdir(parents=True, exist_ok=True)
    torch.set_grad_enabled(False)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    if args.phase == "oracle":
        run_oracle(args, args.result_path)
    elif args.phase == "correctness":
        run_correctness(args, args.result_path)
    else:
        run_benchmark(args, args.result_path)
    print(json.dumps(json.loads(args.result_path.read_text()), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())