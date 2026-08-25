"""Shape-keyed dynamic CUDA Graph cache with static replay buffers."""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import asdict, dataclass
import math
import threading
import time
from typing import Callable, Dict, Iterable, Optional, Tuple

import torch


_DTYPE_TO_NAME = {
    torch.float16: "float16",
    torch.bfloat16: "bfloat16",
    torch.float32: "float32",
}
_NAME_TO_DTYPE = {value: key for key, value in _DTYPE_TO_NAME.items()}
_SUPPORTED_DTYPES = frozenset(_NAME_TO_DTYPE)


class GraphCacheError(RuntimeError):
    """Base class for cache lifecycle and validation failures."""


class UnsupportedShapeError(GraphCacheError):
    """The caller requested a shape not admitted by this cache."""


class ShapeMismatchError(GraphCacheError):
    """The explicit key does not describe the supplied tensors."""


class InputValidationError(GraphCacheError):
    """The inputs cannot be safely bound to a static graph."""


class GraphCaptureError(GraphCacheError):
    """CUDA graph capture failed; no partial entry is retained."""


@dataclass(frozen=True)
class ShapeKey:
    """Every dimension/property that specializes one executable graph.

    batch_size and seq_len affect extents/work; head counts and head_dim affect
    matrix geometry; dtype affects storage/arithmetic; device index/UUID bind
    the CUDA context; layout and op_variant identify addressing/topology; and
    output_dtype fixes the output contract.
    """

    batch_size: int
    seq_len: int
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    dtype: str
    device_index: int
    device_uuid: str = ""
    layout: str = "BHQD_contiguous"
    op_variant: str = "gqa_attention_v1"
    output_dtype: str = ""

    def __post_init__(self) -> None:
        for name in (
            "batch_size",
            "seq_len",
            "num_q_heads",
            "num_kv_heads",
            "head_dim",
        ):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if (
            not isinstance(self.device_index, int)
            or isinstance(self.device_index, bool)
            or self.device_index < 0
        ):
            raise ValueError("device_index must be a non-negative integer")
        if self.num_q_heads % self.num_kv_heads:
            raise ValueError("num_q_heads must be divisible by num_kv_heads")
        if self.dtype not in _SUPPORTED_DTYPES:
            raise ValueError(
                f"unsupported dtype {self.dtype!r}; choose {sorted(_SUPPORTED_DTYPES)}"
            )
        if not self.output_dtype:
            object.__setattr__(self, "output_dtype", self.dtype)
        if self.output_dtype not in _SUPPORTED_DTYPES:
            raise ValueError(f"unsupported output dtype {self.output_dtype!r}")
        if not self.layout or not self.op_variant:
            raise ValueError("layout and op_variant must be non-empty")

    def as_dict(self) -> Dict[str, object]:
        return asdict(self)

    def label(self) -> str:
        return (
            f"B{self.batch_size}_S{self.seq_len}_Q{self.num_q_heads}"
            f"_KV{self.num_kv_heads}_D{self.head_dim}_{self.dtype}"
        )

    @classmethod
    def from_tensors(
        cls,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        op_variant: str = "gqa_attention_v1",
        output_dtype: Optional[str] = None,
    ) -> "ShapeKey":
        _validate_tensor_basics(q, k, v)
        if q.ndim != 3 or k.ndim != 4 or v.ndim != 4:
            raise InputValidationError(
                "expected q[B,Q,D], k[B,KV,S,D], v[B,KV,S,D]"
            )
        if not (q.is_contiguous() and k.is_contiguous() and v.is_contiguous()):
            raise InputValidationError("only contiguous tensors are admitted")
        if q.shape[0] != k.shape[0] or k.shape != v.shape:
            raise InputValidationError("batch, sequence, and KV shapes must agree")
        if q.shape[2] != k.shape[3]:
            raise InputValidationError("q and KV head dimensions must agree")
        if q.shape[1] % k.shape[1]:
            raise InputValidationError("Q heads must be divisible by KV heads")
        if q.dtype != k.dtype or q.dtype != v.dtype:
            raise InputValidationError("q, k, and v must have the same dtype")
        if q.dtype not in _DTYPE_TO_NAME:
            raise InputValidationError(f"dtype {q.dtype} is not supported")
        device_index = q.device.index
        if device_index is None:
            device_index = torch.cuda.current_device()
        return cls(
            batch_size=int(q.shape[0]),
            seq_len=int(k.shape[2]),
            num_q_heads=int(q.shape[1]),
            num_kv_heads=int(k.shape[1]),
            head_dim=int(q.shape[2]),
            dtype=_DTYPE_TO_NAME[q.dtype],
            device_index=int(device_index),
            device_uuid=_device_uuid(q.device),
            op_variant=op_variant,
            output_dtype=output_dtype or _DTYPE_TO_NAME[q.dtype],
        )


@dataclass
class _GraphEntry:
    key: ShapeKey
    graph: torch.cuda.CUDAGraph
    static_q: torch.Tensor
    static_k: torch.Tensor
    static_v: torch.Tensor
    static_out: torch.Tensor
    capture_ms: float
    created_at: float
    last_used: float
    replays: int = 0


def _validate_tensor_basics(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> None:
    if not (
        isinstance(q, torch.Tensor)
        and isinstance(k, torch.Tensor)
        and isinstance(v, torch.Tensor)
    ):
        raise InputValidationError("q, k, and v must be torch tensors")
    if q.device.type != "cuda" or k.device.type != "cuda" or v.device.type != "cuda":
        raise InputValidationError("CUDA tensors are required")
    if q.device != k.device or q.device != v.device:
        raise InputValidationError("q, k, and v must share one CUDA device")


def _device_uuid(device: torch.device) -> str:
    value = getattr(torch.cuda.get_device_properties(device), "uuid", "")
    return str(value) if value is not None else ""


def attention_like(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Small GQA attention-shaped operation for the runtime experiment."""

    if q.shape[1] != k.shape[1]:
        groups = q.shape[1] // k.shape[1]
        k = k.repeat_interleave(groups, dim=1)
        v = v.repeat_interleave(groups, dim=1)
    scale = 1.0 / math.sqrt(q.shape[-1])
    # Explicit singleton query position prevents B and Q from being treated as
    # broadcast batch dimensions when B != Q.
    scores = torch.matmul(
        q.unsqueeze(-2), k.transpose(-1, -2)
    ).squeeze(-2) * scale
    probs = torch.softmax(scores, dim=-1)
    return torch.matmul(probs.unsqueeze(-2), v).squeeze(-2)


def eager_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    with torch.inference_mode():
        return attention_like(q, k, v)


class DynamicCUDAGraphCache:
    """Bounded LRU cache of shape-specialized CUDA graph executables."""

    def __init__(
        self,
        operation: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor] = attention_like,
        *,
        capacity: int = 4,
        supported_keys: Optional[Iterable[ShapeKey]] = None,
        device: Optional[torch.device] = None,
    ) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required")
        self.operation = operation
        self.capacity = int(capacity)
        self.device = torch.device(device or ("cuda", torch.cuda.current_device()))
        if self.device.type != "cuda":
            raise InputValidationError("cache device must be CUDA")
        self._supported = set(supported_keys) if supported_keys is not None else None
        self._entries = OrderedDict()
        self._stream = torch.cuda.Stream(device=self.device)
        self._lock = threading.RLock()
        self._stats = {
            "requests": 0,
            "hits": 0,
            "misses": 0,
            "captures": 0,
            "replays": 0,
            "evictions": 0,
            "capture_errors": 0,
            "unsupported_errors": 0,
            "validation_errors": 0,
        }

    def _observed_key(self, key: ShapeKey, q, k, v) -> ShapeKey:
        _validate_tensor_basics(q, k, v)
        if q.device != self.device:
            raise ShapeMismatchError(
                f"cache is bound to {self.device}, but tensors use {q.device}"
            )
        if q.ndim != 3 or k.ndim != 4 or v.ndim != 4:
            raise ShapeMismatchError("tensor ranks differ from key contract")
        if not (q.is_contiguous() and k.is_contiguous() and v.is_contiguous()):
            raise ShapeMismatchError("tensor layout is not contiguous")
        if q.shape[0] != key.batch_size or k.shape[2] != key.seq_len:
            raise ShapeMismatchError("batch or sequence dimension differs from key")
        if q.shape[1] != key.num_q_heads or k.shape[1] != key.num_kv_heads:
            raise ShapeMismatchError("head dimensions differ from key")
        if q.shape[2] != key.head_dim or k.shape[3] != key.head_dim:
            raise ShapeMismatchError("head_dim differs from key")
        if k.shape != v.shape or q.shape[0] != k.shape[0]:
            raise ShapeMismatchError("KV tensors differ from key-compatible shape")
        if q.dtype != k.dtype or q.dtype != v.dtype:
            raise ShapeMismatchError("input dtypes differ")
        dtype_name = _DTYPE_TO_NAME.get(q.dtype)
        if dtype_name is None:
            raise ShapeMismatchError(f"dtype {q.dtype} is unsupported")
        observed_uuid = _device_uuid(q.device)
        if key.device_uuid and key.device_uuid != observed_uuid:
            raise ShapeMismatchError("device UUID differs from key")
        return ShapeKey(
            batch_size=int(q.shape[0]),
            seq_len=int(k.shape[2]),
            num_q_heads=int(q.shape[1]),
            num_kv_heads=int(k.shape[1]),
            head_dim=int(q.shape[2]),
            dtype=dtype_name,
            device_index=int(q.device.index if q.device.index is not None else 0),
            device_uuid=observed_uuid,
            layout=key.layout,
            op_variant=key.op_variant,
            output_dtype=key.output_dtype,
        )

    def _validate_key(self, key, q, k, v) -> None:
        if not isinstance(key, ShapeKey):
            raise ShapeMismatchError("key must be a ShapeKey")
        observed = self._observed_key(key, q, k, v)
        normalized = (
            key
            if key.device_uuid
            else ShapeKey(**{**key.as_dict(), "device_uuid": observed.device_uuid})
        )
        if normalized != observed:
            raise ShapeMismatchError(
                f"key {key.as_dict()} does not describe observed tensors {observed.as_dict()}"
            )
        if (
            self._supported is not None
            and key not in self._supported
            and normalized not in self._supported
        ):
            raise UnsupportedShapeError(f"shape {key.label()} is not admitted")

    def _capture(self, key, q, k, v) -> _GraphEntry:
        start = time.perf_counter()
        graph = None
        stream = self._stream
        current = torch.cuda.current_stream(self.device)
        try:
            stream.wait_stream(current)
            with torch.cuda.stream(stream), torch.inference_mode():
                static_q = torch.empty_like(q)
                static_k = torch.empty_like(k)
                static_v = torch.empty_like(v)
                static_q.copy_(q)
                static_k.copy_(k)
                static_v.copy_(v)
                warmup_out = self.operation(static_q, static_k, static_v)
                if not isinstance(warmup_out, torch.Tensor):
                    raise TypeError("operation must return one torch.Tensor")
                stream.synchronize()
                del warmup_out
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    static_out = self.operation(static_q, static_k, static_v)
                if not isinstance(static_out, torch.Tensor):
                    raise TypeError("operation must return one torch.Tensor")
                expected_dtype = _NAME_TO_DTYPE[key.output_dtype]
                if static_out.dtype != expected_dtype:
                    raise TypeError(
                        f"operation returned {static_out.dtype}, expected {expected_dtype}"
                    )
                if static_out.shape != static_q.shape:
                    raise TypeError(
                        f"operation returned shape {tuple(static_out.shape)}, "
                        f"expected {tuple(static_q.shape)}"
                    )
            stream.synchronize()
        except Exception as exc:
            self._stats["capture_errors"] += 1
            raise GraphCaptureError(f"capture failed for {key.label()}: {exc}") from exc
        now = time.time()
        return _GraphEntry(
            key=key,
            graph=graph,
            static_q=static_q,
            static_k=static_k,
            static_v=static_v,
            static_out=static_out,
            capture_ms=(time.perf_counter() - start) * 1000.0,
            created_at=now,
            last_used=now,
        )

    def _evict_one(self) -> None:
        old_key, old_entry = self._entries.popitem(last=False)
        self._stream.synchronize()
        reset = getattr(old_entry.graph, "reset", None)
        if callable(reset):
            try:
                reset()
            except Exception:
                pass
        del old_key, old_entry
        self._stats["evictions"] += 1

    def _replay(self, entry, q, k, v):
        current = torch.cuda.current_stream(self.device)
        self._stream.wait_stream(current)
        with torch.cuda.stream(self._stream), torch.inference_mode():
            entry.static_q.copy_(q)
            entry.static_k.copy_(k)
            entry.static_v.copy_(v)
            entry.graph.replay()
            result = entry.static_out.clone()
        current.wait_stream(self._stream)
        entry.replays += 1
        self._stats["replays"] += 1
        entry.last_used = time.time()
        return result

    def run(self, key: ShapeKey, q, k, v):
        """Capture one miss, then update static buffers and replay."""

        with self._lock:
            self._stats["requests"] += 1
            try:
                self._validate_key(key, q, k, v)
            except UnsupportedShapeError:
                self._stats["unsupported_errors"] += 1
                raise
            except (ShapeMismatchError, InputValidationError):
                self._stats["validation_errors"] += 1
                raise
            entry = self._entries.get(key)
            if entry is None:
                self._stats["misses"] += 1
                entry = self._capture(key, q, k, v)
                if len(self._entries) >= self.capacity:
                    self._evict_one()
                self._entries[key] = entry
                self._stats["captures"] += 1
            else:
                self._stats["hits"] += 1
                self._entries.move_to_end(key)
            return self._replay(entry, q, k, v)

    def contains(self, key: ShapeKey) -> bool:
        return key in self._entries

    def stats(self) -> Dict[str, object]:
        with self._lock:
            data = dict(self._stats)
            data.update(
                {
                    "capacity": self.capacity,
                    "size": len(self._entries),
                    "keys": [key.as_dict() for key in self._entries],
                    "entry_replays": {
                        key.label(): entry.replays for key, entry in self._entries.items()
                    },
                }
            )
            return data

    def entry_capture_ms(self, key: ShapeKey) -> float:
        entry = self._entries.get(key)
        if entry is None:
            raise KeyError(key)
        return float(entry.capture_ms)

    def clear(self) -> None:
        with self._lock:
            self._stream.synchronize()
            for entry in self._entries.values():
                reset = getattr(entry.graph, "reset", None)
                if callable(reset):
                    try:
                        reset()
                    except Exception:
                        pass
            self._entries.clear()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.clear()
