# Results

## Paged KV

Layout: `[num_physical_blocks, block_size, num_kv_heads, head_dim]`. The oracle covers non-contiguous physical blocks, partial/exact block boundaries, MHA/GQA/MQA, and independent FP32 reference computation. The GQA prototype uses 32 query heads and 8 KV heads.

## Hopper evidence

- H1 Triton FP8 GEMM: explicit E4M3 scaling, 10 shapes, FP32 oracle — VALID_IMPLEMENTATION.
- H2 WGMMA/HGMMA/QGMMA: compiler-generated instruction-path verification only; no performance claim.
- H3 TMA standalone copy: 6/6 exact correctness.
- H4 async pipeline: EXPLORATORY; overlap not proven.
- H5 2-CTA cluster/DSMEM: cross-rank exchange with `cluster.sync()` matched the host oracle — VALID_IMPLEMENTATION.

## CUDA Graph

The microbenchmark reduced host submission from about 11.3–11.9 µs to 2.9–3.0 µs, while device latency improved only 0.8–2.6%. The dynamic cache recorded 3 captures, 15 hits, and zero correctness errors across 64/128/256 shape buckets.
