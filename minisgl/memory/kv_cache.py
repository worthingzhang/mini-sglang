"""Paged KV Cache Pool implementation.

Direction B extension point:
Subclass or configure `BaseKVCachePool` to support INT8 / FP8 KV cache
quantization & dequantization inside `store_kv` / `get_kv_buffer`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import deque

import torch


class KVPoolOutOfMemoryError(RuntimeError):
    """Raised when PagedKVCachePool cannot satisfy an atomic allocation request."""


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
        allocate_on_init: bool = False,
    ) -> None:
        if max_total_tokens <= 0:
            raise ValueError(f"max_total_tokens must be > 0, got {max_total_tokens}")
        self.num_layers = num_layers
        self.max_total_tokens = max_total_tokens
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.dtype = dtype
        self.device = torch.device(device)

        self.k_buffer: list[torch.Tensor] = []
        self.v_buffer: list[torch.Tensor] = []

        # Free-list of physical slot IDs + active set for double-free / bounds checks
        self._free_slots: deque[int] = deque(range(max_total_tokens))
        self._allocated: set[int] = set()

        if allocate_on_init:
            self.allocate_buffers()

    def allocate_buffers(self) -> None:
        """Pre-allocate contiguous GPU/CPU tensors for K and V across all layers."""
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
        """Atomically allocate `num_tokens` physical slot IDs."""
        if num_tokens < 0:
            raise ValueError(f"num_tokens must be >= 0, got {num_tokens}")
        if num_tokens == 0:
            return torch.empty(0, dtype=torch.long, device=self.device)
        if num_tokens > len(self._free_slots):
            raise KVPoolOutOfMemoryError(
                f"Requested {num_tokens} KV slots, but only {len(self._free_slots)} available "
                f"(capacity={self.max_total_tokens})."
            )

        slots = [self._free_slots.popleft() for _ in range(num_tokens)]
        self._allocated.update(slots)
        return torch.tensor(slots, dtype=torch.long, device=self.device)

    def free(self, indices: torch.Tensor | list[int]) -> None:
        """Return physical slot IDs back to the free pool with safety validation."""
        if isinstance(indices, torch.Tensor):
            slot_list = indices.detach().cpu().tolist()
        else:
            slot_list = list(indices)

        if not slot_list:
            return

        # Validate atomically before mutating state so partial frees never occur
        seen: set[int] = set()
        for slot in slot_list:
            if not (0 <= slot < self.max_total_tokens):
                raise ValueError(
                    f"KV slot index {slot} out of bounds [0, {self.max_total_tokens})"
                )
            if slot not in self._allocated or slot in seen:
                raise ValueError(f"Double-free or unallocated KV slot detected: {slot}")
            seen.add(slot)

        for slot in slot_list:
            self._allocated.remove(slot)
            self._free_slots.append(slot)

    def available_size(self) -> int:
        return len(self._free_slots)

    def used_size(self) -> int:
        return len(self._allocated)

    def store_kv(
        self,
        layer_id: int,
        loc: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
    ) -> None:
        if not self.k_buffer:
            raise RuntimeError("KV buffers not allocated. Call allocate_buffers() first.")
        if loc.numel() == 0:
            return
        self.k_buffer[layer_id][loc] = k
        self.v_buffer[layer_id][loc] = v

    def get_kv_buffer(self, layer_id: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.k_buffer[layer_id], self.v_buffer[layer_id]


class SimpleKVCachePool(BaseKVCachePool):
    """Minimal bump-pointer KV cache pool kept for baseline reference."""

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
        self.device = torch.device(device)
        shape = (max_total_tokens, num_kv_heads, head_dim)
        self.k_buffer = [
            torch.empty(shape, dtype=dtype, device=self.device) for _ in range(num_layers)
        ]
        self.v_buffer = [
            torch.empty(shape, dtype=dtype, device=self.device) for _ in range(num_layers)
        ]
        self._cursor = 0

    def alloc(self, num_tokens: int) -> torch.Tensor:
        if self._cursor + num_tokens > self.max_total_tokens:
            raise KVPoolOutOfMemoryError("SimpleKVCachePool out of capacity")
        slots = torch.arange(
            self._cursor, self._cursor + num_tokens, dtype=torch.long, device=self.device
        )
        self._cursor += num_tokens
        return slots

    def free(self, indices: torch.Tensor | list[int]) -> None:
        pass

    def available_size(self) -> int:
        return self.max_total_tokens - self._cursor

    def store_kv(
        self,
        layer_id: int,
        loc: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
    ) -> None:
        self.k_buffer[layer_id][loc] = k
        self.v_buffer[layer_id][loc] = v

    def get_kv_buffer(self, layer_id: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.k_buffer[layer_id], self.v_buffer[layer_id]
