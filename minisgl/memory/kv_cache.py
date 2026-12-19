"""Paged KV Cache Pool abstraction.

Direction B extension point:
Subclass or configure `BaseKVCachePool` to support INT8 / FP8 KV cache
quantization & dequantization inside `store_kv` / `get_kv`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch


class BaseKVCachePool(ABC):
    """Abstract interface for physical KV cache memory management."""

    @abstractmethod
    def alloc(self, num_tokens: int) -> torch.Tensor:
        """Allocate `num_tokens` physical KV cache slot indices."""

    @abstractmethod
    def free(self, indices: torch.Tensor | list[int]) -> None:
        """Return physical KV cache slot indices back to the free pool."""

    @abstractmethod
    def available_size(self) -> int:
        """Number of currently free KV token slots."""

    @abstractmethod
    def store_kv(
        self,
        layer_id: int,
        loc: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
    ) -> None:
        """Write key/value tensors into the specified physical slot locations."""

    @abstractmethod
    def get_kv_buffer(self, layer_id: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (k_buffer, v_buffer) for a given transformer layer."""


class PagedKVCachePool(BaseKVCachePool):
    """Token-level paged KV cache pool (SGLang TokenToKVPool style).

    Layout per layer: [max_total_tokens, num_kv_heads, head_dim]
    """

    def __init__(
        self,
        num_layers: int,
        max_total_tokens: int,
        num_kv_heads: int,
        head_dim: int,
        dtype: torch.dtype,
        device: torch.device | str,
    ) -> None:
        self.num_layers = num_layers
        self.max_total_tokens = max_total_tokens
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.dtype = dtype
        self.device = torch.device(device)

        # Pre-allocate contiguous KV buffers per layer
        self.k_buffer: list[torch.Tensor] = []
        self.v_buffer: list[torch.Tensor] = []
        self._free_slots: list[int] = list(range(max_total_tokens))

    def allocate_buffers(self) -> None:
        """Materialize GPU tensors for K and V buffers."""
        shape = (self.max_total_tokens, self.num_kv_heads, self.head_dim)
        self.k_buffer = [
            torch.empty(shape, dtype=self.dtype, device=self.device)
            for _ in range(self.num_layers)
        ]
        self.v_buffer = [
            torch.empty(shape, dtype=self.dtype, device=self.device)
            for _ in range(self.num_layers)
        ]

    def alloc(self, num_tokens: int) -> torch.Tensor:
        # TODO (Stage 1 - Core): Implement slot allocation with OOM check
        raise NotImplementedError("TODO: Implement PagedKVCachePool.alloc in Stage 1")

    def free(self, indices: torch.Tensor | list[int]) -> None:
        # TODO (Stage 1 - Core): Return freed slots to self._free_slots
        raise NotImplementedError("TODO: Implement PagedKVCachePool.free in Stage 1")

    def available_size(self) -> int:
        return len(self._free_slots)

    def store_kv(
        self,
        layer_id: int,
        loc: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
    ) -> None:
        # TODO (Stage 1 - Core): Scatter k, v into k_buffer[layer_id][loc], v_buffer[layer_id][loc]
        raise NotImplementedError("TODO: Implement PagedKVCachePool.store_kv in Stage 1")

    def get_kv_buffer(self, layer_id: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.k_buffer[layer_id], self.v_buffer[layer_id]
