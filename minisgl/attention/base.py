"""Pluggable Attention Backend abstraction.

Direction A extension point:
Implement `TritonAttentionBackend` or `FlashInferBackend` as subclasses of
`AttentionBackend` without modifying model or scheduler code.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch

from minisgl.config import AttentionBackendType
from minisgl.core.batch import Batch
from minisgl.memory.kv_cache import BaseKVCachePool


class AttentionBackend(ABC):
    """Abstract attention backend separating kernel execution from model layers."""

    def init_forward_metadata(self, batch: Batch) -> None:
        """Optional hook called once per forward step before running transformer layers.
        Useful for building FlashInfer/Triton ragged indptr tables or CUDA Graph metadata.
        """

    @abstractmethod
    def forward_prefill(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer_id: int,
        batch: Batch,
        kv_pool: BaseKVCachePool,
    ) -> torch.Tensor:
        """Compute causal self-attention during Prefill (with optional cached prefix)."""

    @abstractmethod
    def forward_decode(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer_id: int,
        batch: Batch,
        kv_pool: BaseKVCachePool,
    ) -> torch.Tensor:
        """Compute paged attention during Decode (1 query token per sequence)."""


class TorchSDPABackend(AttentionBackend):
    """Reference PyTorch SDPA backend for Stage 1 correctness verification."""

    def forward_prefill(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer_id: int,
        batch: Batch,
        kv_pool: BaseKVCachePool,
    ) -> torch.Tensor:
        # TODO (Stage 1): Store K/V into kv_pool and run causal SDPA over full seq (prefix + new)
        raise NotImplementedError("TODO: Implement TorchSDPABackend.forward_prefill in Stage 1")

    def forward_decode(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer_id: int,
        batch: Batch,
        kv_pool: BaseKVCachePool,
    ) -> torch.Tensor:
        # TODO (Stage 1): Store new K/V into kv_pool, gather paged K/V per req, run SDPA
        raise NotImplementedError("TODO: Implement TorchSDPABackend.forward_decode in Stage 1")


def create_attention_backend(backend_type: AttentionBackendType) -> AttentionBackend:
    """Factory for instantiating the configured attention backend."""
    if backend_type == AttentionBackendType.TORCH_SDPA:
        return TorchSDPABackend()
    raise NotImplementedError(
        f"Attention backend '{backend_type.value}' is not implemented yet. "
        "Add your Triton/FlashInfer backend in minisgl/attention/."
    )
