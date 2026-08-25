"""Loader and reference oracle for the original CUDA paged-decode kernel."""
from __future__ import annotations

import os
from pathlib import Path
import threading

import torch

_EXT = None
_LOCK = threading.Lock()


def _extension():
    global _EXT
    if _EXT is not None:
        return _EXT
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the paged decode path")
    with _LOCK:
        if _EXT is None:
            from torch.utils.cpp_extension import load
            root = Path(__file__).resolve().parents[1]
            os.environ.setdefault("TORCH_EXTENSIONS_DIR", str(root / "artifacts" / "torch_extensions"))
            _EXT = load(
                name="phase6_paged_decode_ext",
                sources=[str(Path(__file__).with_name("cuda_paged_decode.cu"))],
                extra_cuda_cflags=["-O3", "--use_fast_math"],
                verbose=False,
            )
    return _EXT


def paged_decode(q: torch.Tensor, pool: torch.Tensor, table: torch.Tensor, lens: torch.Tensor) -> torch.Tensor:
    return _extension().paged_decode(q, pool, table, lens)


def reference_decode(q: torch.Tensor, pool: torch.Tensor, table: torch.Tensor, lens: torch.Tensor) -> torch.Tensor:
    """Independent PyTorch oracle; loops are small by design for correctness."""
    import math
    outputs = []
    groups = q.shape[1] // pool.shape[2]
    for b in range(q.shape[0]):
        seq = int(lens[b].item())
        pages = [int(x) for x in table[b, : (seq + pool.shape[3] - 1) // pool.shape[3]].tolist()]
        k = torch.cat([pool[p, 0, :, :, :] for p in pages], dim=1)[:, :seq, :]
        v = torch.cat([pool[p, 1, :, :, :] for p in pages], dim=1)[:, :seq, :]
        k = k.repeat_interleave(groups, dim=0)
        v = v.repeat_interleave(groups, dim=0)
        score = torch.einsum("hd,hsd->hs", q[b], k) / math.sqrt(q.shape[-1])
        prob = torch.softmax(score, dim=-1)
        outputs.append(torch.einsum("hs,hsd->hd", prob, v))
    return torch.stack(outputs, dim=0)