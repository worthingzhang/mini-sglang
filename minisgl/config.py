"""Configuration dataclasses for Mini-SGLang.

All future optimization directions (Attention backend, KV quantization,
Tensor Parallelism, Speculative Decoding / CUDA Graph) are configured here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class AttentionBackendType(str, Enum):
    """Selectable attention kernel backends (Direction A)."""

    TORCH_SDPA = "torch_sdpa"
    TRITON = "triton"
    FLASHINFER = "flashinfer"


class KVCacheDtype(str, Enum):
    """KV Cache storage precision (Direction B)."""

    AUTO = "auto"  # Match model dtype (e.g., bf16/fp16)
    FP16 = "fp16"
    BF16 = "bf16"
    INT8 = "int8"
    FP8_E4M3 = "fp8_e4m3"


@dataclass
class ParallelConfig:
    """Multi-GPU parallelism configuration (Direction C)."""

    tp_size: int = 1
    tp_rank: int = 0
    dp_size: int = 1

    def __post_init__(self) -> None:
        if self.tp_size < 1:
            raise ValueError(f"tp_size must be >= 1, got {self.tp_size}")
        if not (0 <= self.tp_rank < self.tp_size):
            raise ValueError(f"tp_rank must be in [0, {self.tp_size}), got {self.tp_rank}")


@dataclass
class SamplingParams:
    """Per-request decoding / sampling parameters."""

    max_new_tokens: int = 128
    temperature: float = 0.0  # 0.0 => greedy decoding
    top_p: float = 1.0
    top_k: int = -1
    stop_token_ids: list[int] = field(default_factory=list)
    ignore_eos: bool = False

    def __post_init__(self) -> None:
        if self.max_new_tokens < 1:
            raise ValueError("max_new_tokens must be >= 1")
        if self.temperature < 0.0:
            raise ValueError("temperature must be >= 0.0")
        if not (0.0 < self.top_p <= 1.0):
            raise ValueError("top_p must be in (0.0, 1.0]")

    @property
    def is_greedy(self) -> bool:
        return self.temperature == 0.0 or self.top_k == 1


@dataclass
class EngineConfig:
    """Top-level configuration for MiniSGLEngine."""

    model_path: str
    dtype: str = "bfloat16"
    device: str = "cuda:0"

    # Memory & scheduling
    max_num_reqs: int = 32
    max_total_tokens: int = 4096
    max_seq_len: int = 4096
    page_size: int = 1  # 1 = token-level paging (SGLang style), >1 = block-level paging
    enable_radix_cache: bool = True

    # Extensible optimization toggles
    attention_backend: AttentionBackendType = AttentionBackendType.TORCH_SDPA
    kv_cache_dtype: KVCacheDtype = KVCacheDtype.AUTO
    enable_cuda_graph: bool = False
    cuda_graph_bs: list[int] = field(default_factory=lambda: [1, 2, 4, 8, 16, 32])
    parallel: ParallelConfig = field(default_factory=ParallelConfig)

    # Direction D: Speculative decoding (optional draft model)
    draft_model_path: Optional[str] = None
    num_speculative_tokens: int = 0
