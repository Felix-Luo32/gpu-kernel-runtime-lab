# GPU Kernel Runtime Lab

CUDA, Triton, paged-KV, and graph-runtime prototypes validated with explicit correctness oracles and bounded performance claims.

## Why

The lab separates kernel correctness, compiler-path evidence, microbenchmarks, and serving claims so that one level is not presented as another.

## Architecture

```mermaid
flowchart LR
  S[Scheduler] --> K[KV manager / block table]
  K --> P[Paged decode]
  P --> G[Shape-keyed CUDA Graph cache]
  G --> O[Correctness oracle + benchmark]
```

## Key Features

- Triton FP8 GEMM with explicit E4M3 scaling and FP32 oracle.
- FlashAttention/SDPA oracle path and paged KV with non-contiguous block lookup.
- MHA/GQA/MQA correctness, including 32Q/8KV paged decode.
- CUDA Graph cache and minimal runtime components.
- Hopper TMA/compiler-path studies and 2-CTA cluster/DSMEM exchange.

## Reproduce

CPU-only structural tests:

```bash
python -m py_compile triton/*/*.py kv/*.py cuda/graph_cache/*.py mini_runtime/*.py
pytest -q
```

Python 3.10 was used. Triton/PyTorch tests require CUDA; FP8, TMA, compiler-path, and DSMEM experiments require an H100-class SM90 GPU. Multi-GPU serving results are documentation-only here.

## Results

- Fused RMSNorm: 24/24 FP16/BF16 correctness cases; 5.596×–12.113× versus an explicitly defined PyTorch eager composite baseline. **This is NOT a comparison against a production fused RMSNorm library.**
- FlashInfer: 1.26×–4.90× only on an H100 single-layer fixed GQA paged-decode matrix; not a serving speedup.
- CUDA Graph host submission: approximately 11.3–11.9 µs to 2.9–3.0 µs; device latency improved only about 0.8–2.6%.
- Dynamic graph cache: 3 captures, 15 replay hits, zero correctness errors for 64/128/256 buckets.

## What Did Not Work

The async-pipeline experiment remains exploratory; overlap was not proven. Compiler-generated WGMMA/HGMMA/QGMMA evidence is compiler-path verification, not handwritten WGMMA and carries no H2 performance claim.

## Limitations

These are prototypes and microbenchmarks, not production serving acceleration. See [LIMITATIONS.md](LIMITATIONS.md).

## Repository Structure

- `triton/`, `cuda/`, `kv/`: extracted implementations.
- `mini_runtime/`: scheduler, KV manager, paged decode, graph cache.
- `tests/`: correctness tests.
- `results/representative/`: curated evidence only.
