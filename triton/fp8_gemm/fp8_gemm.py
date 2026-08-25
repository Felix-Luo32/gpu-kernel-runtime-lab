#!/usr/bin/env python3
"""Real Hopper FP8 GEMM probe used by the Phase 1 artifact runner.

The runner deliberately keeps the FP32 matmul oracle separate from the FP8
path.  A case is timed only after its FP8 result passes the stated gate.
"""

import csv
import json
import math
import os
import statistics
import sys
from pathlib import Path

import torch


SEED = 20260820
FP8 = torch.float8_e4m3fn
FP8_MAX = float(torch.finfo(FP8).max)
ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
SHAPES = [
    (1, 256, 64),       # boundary M=1, non-square
    (5, 128, 80),       # odd M, non-square, aligned N
    (31, 128, 144),     # boundary-adjacent M, non-square
    (128, 4096, 4096),  # larger square throughput case
    (5, 128, 77),       # explicit unsupported N constraint probe
]


def quantize(x: torch.Tensor):
    scale = torch.clamp(x.float().abs().max() / FP8_MAX,
                        min=torch.finfo(torch.float32).tiny)
    q = torch.clamp(x.float() / scale, -FP8_MAX, FP8_MAX).to(FP8)
    return q, scale.float()


def percentile(values, q):
    ordered = sorted(values)
    x = (len(ordered) - 1) * q
    lo, hi = math.floor(x), math.ceil(x)
    return ordered[lo] if lo == hi else ordered[lo] + (ordered[hi] - ordered[lo]) * (x - lo)


def measure(fn, warmup=20, iterations=50):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(iterations):
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        fn()
        end.record()
        end.synchronize()
        samples.append(float(begin.elapsed_time(end)) * 1000.0)
    return {
        "warmup": warmup,
        "iterations": iterations,
        "unit": "us",
        "samples_us": samples,
        "mean_us": statistics.mean(samples),
        "median_us": statistics.median(samples),
        "p50_us": percentile(samples, 0.50),
        "p95_us": percentile(samples, 0.95),
        "std_us": statistics.stdev(samples) if len(samples) > 1 else 0.0,
    }


def error_metrics(output, reference):
    diff = (output.float() - reference.float()).abs()
    ref = reference.float()
    rel_l2 = torch.linalg.vector_norm(diff) / torch.linalg.vector_norm(ref).clamp_min(1e-12)
    cosine = torch.nn.functional.cosine_similarity(output.float().flatten(), ref.flatten(), dim=0)
    # E4M3 per-tensor absmax quantization normally gives a few percent L2 error.
    # The gate is intentionally loose enough for quantization, but rejects wrong
    # layouts/scales and grossly incorrect kernels.
    max_abs_limit = 0.12 * float(ref.abs().max()) + 1e-3
    metrics = {
        "max_abs_error": float(diff.max()),
        "max_abs_tolerance": max_abs_limit,
        "mean_abs_error": float(diff.mean()),
        "relative_l2_error": float(rel_l2),
        "cosine_similarity": float(cosine),
    }
    metrics["pass"] = bool(
        metrics["cosine_similarity"] >= 0.99
        and metrics["relative_l2_error"] <= 0.10
        and metrics["max_abs_error"] <= max_abs_limit
    )
    return metrics


def scaled_mm(qa, qb, scale_a, scale_b):
    return torch._scaled_mm(
        qa, qb, scale_a=scale_a, scale_b=scale_b,
        out_dtype=torch.bfloat16,
    )


def run_case(m, k, n):
    seed = SEED + 1009 * m + 17 * k + n
    torch.manual_seed(seed)
    a_fp32 = torch.randn((m, k), device="cuda", dtype=torch.float32)
    b_fp32 = torch.randn((k, n), device="cuda", dtype=torch.float32)
    qa, scale_a = quantize(a_fp32)
    # cuBLASLt FP8 expects B in a column-major view.  The storage is a
    # contiguous transpose while the exposed tensor remains KxN.
    qb_storage, scale_b = quantize(b_fp32.t().contiguous())
    qb = qb_storage.t()
    reference = torch.matmul(a_fp32, b_fp32)
    item = {
        "shape": {"M": m, "K": k, "N": n},
        "seed": seed,
        "fp8_format": "E4M3FN",
        "input_dtype": "FP8_E4M3FN",
        "accumulator_dtype": "FP32 (backend)",
        "output_dtype": "BF16",
        "scale_semantics": "per-tensor dynamic absmax / 448",
        "scale_a": float(scale_a),
        "scale_b": float(scale_b),
        "a_stride": list(qa.stride()),
        "b_stride": list(qb.stride()),
    }
    try:
        fp8_output = scaled_mm(qa, qb, scale_a, scale_b)
        torch.cuda.synchronize()
    except Exception as exc:
        item.update({
            "supported": False,
            "constraint_reason": str(exc),
            "correctness": None,
            "timing": None,
        })
        return item

    correctness = error_metrics(fp8_output, reference)
    bf16_a = a_fp32.to(torch.bfloat16)
    bf16_b = b_fp32.to(torch.bfloat16)
    bf16_fn = lambda: torch.matmul(bf16_a, bf16_b)
    fp8_fn = lambda: scaled_mm(qa, qb, scale_a, scale_b)
    timings = {"torch_bf16": measure(bf16_fn)}
    if not correctness["pass"]:
        # Preserve correctness evidence, but do not produce a performance claim.
        item.update({"supported": True, "correctness": correctness, "timing": None})
        return item
    timings["torch_scaled_mm_fp8"] = measure(fp8_fn)
    flops = 2.0 * m * k * n
    for timing in timings.values():
        timing["tflops_from_median"] = flops / (timing["median_us"] * 1e6)
    item.update({"supported": True, "correctness": correctness, "timing": timings})
    return item


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    if not torch.cuda.is_available() or not hasattr(torch, "_scaled_mm"):
        summary = {
            "status": "BLOCKED",
            "reason": "CUDA or torch._scaled_mm FP8 API unavailable",
            "torch": torch.__version__,
            "cuda_available": bool(torch.cuda.is_available()),
            "scaled_mm_available": bool(hasattr(torch, "_scaled_mm")),
        }
        (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps(summary), flush=True)
        return 0

    cases = []
    for shape in SHAPES:
        item = run_case(*shape)
        cases.append(item)
        print(json.dumps({
            "shape": item["shape"],
            "supported": item["supported"],
            "pass": item["correctness"]["pass"] if item["correctness"] else None,
            "fp8_median_us": item["timing"]["torch_scaled_mm_fp8"]["median_us"]
            if item["timing"] and "torch_scaled_mm_fp8" in item["timing"] else None,
            "constraint_reason": item.get("constraint_reason"),
        }), flush=True)
    (RESULTS / "cases.json").write_text(json.dumps(cases, indent=2) + "\n")

    valid_cases = [x for x in cases if x["supported"]]
    unsupported = [x for x in cases if not x["supported"]]
    passed = [x for x in valid_cases if x["correctness"] and x["correctness"]["pass"]]
    timed = [x for x in passed if x["timing"] and "torch_scaled_mm_fp8" in x["timing"]]
    rows = []
    with (RESULTS / "raw_samples.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["M", "K", "N", "method", "iteration", "latency_us"])
        for item in timed:
            shape = item["shape"]
            for method, timing in item["timing"].items():
                for i, value in enumerate(timing["samples_us"], 1):
                    writer.writerow([shape["M"], shape["K"], shape["N"], method, i, value])
                rows.append({
                    "M": shape["M"], "K": shape["K"], "N": shape["N"],
                    "method": method, "median_us": timing["median_us"],
                    "p50_us": timing["p50_us"], "p95_us": timing["p95_us"],
                    "mean_us": timing["mean_us"],
                    "tflops_from_median": timing["tflops_from_median"],
                })
    if rows:
        with (RESULTS / "summary.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    status = "VALID" if len(passed) == len(valid_cases) and valid_cases else "INVALID"
    summary = {
        "status": status,
        "classification": status,
        "correctness_oracle": "torch.matmul(FP32 inputs)",
        "correctness_gate": "cosine >= 0.99, relative L2 <= 0.10, max_abs <= 0.12*max_abs(reference)+1e-3",
        "cases_total": len(cases),
        "supported_cases": len(valid_cases),
        "correctness_passed": len(passed),
        "timed_cases": len(timed),
        "unsupported_cases": [x["shape"] for x in unsupported],
        "unsupported_constraints": [x.get("constraint_reason") for x in unsupported],
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "device": torch.cuda.get_device_name(0),
        "physical_gpu_mapping": "CUDA_VISIBLE_DEVICES=5 -> in-process cuda:0 -> physical GPU5",
    }
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (RESULTS / "README.md").write_text(
        "# Phase 1 FP8 GEMM\n\n"
        "FP8 E4M3FN operands use per-tensor absmax/448 scales and a BF16 output. "
        "The FP32 matmul is the correctness oracle. Unsupported shapes are retained "
        "as explicit constraint probes and are never timed.\n"
    )
    (RESULTS / "STATUS.md").write_text(f"# FP8 GEMM Status\n\n**{status}**\n")
    return 0 if status == "VALID" else 2


if __name__ == "__main__":
    raise SystemExit(main())
