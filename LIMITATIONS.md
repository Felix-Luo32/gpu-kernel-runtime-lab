# Limitations

- Microbenchmark speedups are not serving speedups.
- RMSNorm baseline is PyTorch eager composite, not a production fused library.
- FlashInfer numbers apply only to the fixed single-layer H100 matrix.
- Async overlap and production graph-cache acceleration are not claimed.
- CUDA/PTX/SASS behavior is toolchain- and architecture-specific.
