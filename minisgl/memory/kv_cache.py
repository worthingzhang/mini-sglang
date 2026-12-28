"""Zero-sync GPU-resident Paged KV Cache Pools (BF16/FP16 & Real INT8).

Key design:
1. GPU-resident 1D `int32` free-slot stack (`_free_slots`, `_free_top`) eliminates
   Python deque/set overhead and per-step `list -> GPU` H2D copies.
2. Physical slot 0 is permanently reserved as a dummy padding slot for CUDA Graph
   batch padding; allocatable slots are `1 .. max_total_tokens`.
3. `QuantizedKVCachePool` stores K/V natively as `torch.int8` with per-token-head
   FP16 scales, written via fused Triton `quant_and_store_kv_kernel`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch


class KVPoolOutOfMemoryError(RuntimeError):
    """Raised when a KV cache pool cannot satisfy an atomic allocation request."""


class BaseKVCachePool(ABC):
    """Abstract interface for physical KV cache memory management."""

    is_quantized: bool = False
    dummy_slot: int = 0

    @abstractmethod
    def alloc(self, num_tokens: int) -> torch.Tensor:
        """Atomically allocate `num_tokens` physical KV cache slot indices (int32)."""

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

    def get_kv_scale_buffer(self, layer_id: int) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Return (k_scale_buffer, v_scale_buffer) for quantized pools, or None."""
        return None

    def memory_bytes(self) -> int:
        """Total allocated bytes for KV data (and scales, if quantized)."""
        return 0


class PagedKVCachePool(BaseKVCachePool):
    """Token-level paged KV cache pool with GPU-resident int32 free-slot stack.

    Layout per layer: [max_total_tokens + 1, num_kv_heads, head_dim]
    Slot 0 is reserved as the dummy padding slot (zero-initialized).
    Valid allocatable slots: 1 .. max_total_tokens.
    """

    is_quantized: bool = False
    dummy_slot: int = 0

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

        # GPU-resident 1D int32 stack: slots [1 .. max_total_tokens] (descending so pop yields 1,2,3...)
        self._free_slots = torch.arange(
            max_total_tokens, 0, -1, dtype=torch.int32, device=self.device
        )
        self._free_top: int = max_total_tokens

        if allocate_on_init:
            self.allocate_buffers()

    def allocate_buffers(self) -> None:
        """Pre-allocate contiguous GPU/CPU tensors for K and V across all layers."""
        shape = (self.max_total_tokens + 1, self.num_kv_heads, self.head_dim)
        self.k_buffer = [
            torch.zeros(shape, dtype=self.dtype, device=self.device)
            for _ in range(self.num_layers)
        ]
        self.v_buffer = [
            torch.zeros(shape, dtype=self.dtype, device=self.device)
            for _ in range(self.num_layers)
        ]

    def alloc(self, num_tokens: int) -> torch.Tensor:
        """O(1) zero-sync GPU tensor-slice allocation (returns int32 tensor on self.device)."""
        if num_tokens < 0:
            raise ValueError(f"num_tokens must be >= 0, got {num_tokens}")
        if num_tokens == 0:
            return torch.empty(0, dtype=torch.int32, device=self.device)
        if num_tokens > self._free_top:
            raise KVPoolOutOfMemoryError(
                f"Requested {num_tokens} KV slots, but only {self._free_top} available "
                f"(capacity={self.max_total_tokens})."
            )

        new_top = self._free_top - num_tokens
        slots = self._free_slots[new_top : self._free_top].clone()
        self._free_top = new_top
        return slots

    def free(self, indices: torch.Tensor | list[int]) -> None:
        """Zero-sync GPU tensor-slice free back onto the int32 free stack."""
        if isinstance(indices, torch.Tensor):
            n = int(indices.numel())
            if n == 0:
                return
            if self._free_top + n > self.max_total_tokens:
                raise ValueError(
                    f"Double-free detected: freeing {n} slots exceeds capacity "
                    f"(free_top={self._free_top}, capacity={self.max_total_tokens})"
                )
            idx_gpu = indices.to(device=self.device, dtype=torch.int32, non_blocking=True)
        else:
            n = len(indices)
            if n == 0:
                return
            if self._free_top + n > self.max_total_tokens:
                raise ValueError(
                    f"Double-free detected: freeing {n} slots exceeds capacity "
                    f"(free_top={self._free_top}, capacity={self.max_total_tokens})"
                )
            for s in indices:
                if not (1 <= s <= self.max_total_tokens):
                    raise ValueError(
                        f"KV slot index {s} out of bounds [1, {self.max_total_tokens}]"
                    )
            if len(set(indices)) != n:
                raise ValueError("Double-free detected: duplicate slot in free() call")
            idx_gpu = torch.tensor(indices, dtype=torch.int32, device=self.device)

        self._free_slots[self._free_top : self._free_top + n].copy_(idx_gpu)
        self._free_top += n

    def available_size(self) -> int:
        return self._free_top

    def used_size(self) -> int:
        return self.max_total_tokens - self._free_top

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
        if self.device.type == "cuda" and k.is_cuda:
            from minisgl.kernels.kv_quant import store_kv_bf16

            store_kv_bf16(k, v, loc, self.k_buffer[layer_id], self.v_buffer[layer_id])
        else:
            loc_long = loc.long()
            self.k_buffer[layer_id][loc_long] = k
            self.v_buffer[layer_id][loc_long] = v

    def get_kv_buffer(self, layer_id: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.k_buffer[layer_id], self.v_buffer[layer_id]

    def memory_bytes(self) -> int:
        if not self.k_buffer:
            return 0
        per_layer = self.k_buffer[0].numel() * self.k_buffer[0].element_size() * 2
        return per_layer * self.num_layers


class QuantizedKVCachePool(PagedKVCachePool):
    """Real INT8 KV Cache Pool with per-token-head FP16 scales and fused Triton write.

    Storage per layer:
    - k_buffer, v_buffer: [max_total_tokens + 1, num_kv_heads, head_dim], torch.int8
    - k_scale_buffer, v_scale_buffer: [max_total_tokens + 1, num_kv_heads], torch.float16
    """

    is_quantized: bool = True

    def __init__(
        self,
        num_layers: int,
        max_total_tokens: int,
        num_kv_heads: int,
        head_dim: int,
        device: torch.device | str,
        scale_dtype: torch.dtype = torch.float16,
        allocate_on_init: bool = False,
    ) -> None:
        self.scale_dtype = scale_dtype
        self.k_scale_buffer: list[torch.Tensor] = []
        self.v_scale_buffer: list[torch.Tensor] = []
        super().__init__(
            num_layers=num_layers,
            max_total_tokens=max_total_tokens,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            dtype=torch.int8,
            device=device,
            allocate_on_init=allocate_on_init,
        )

    def allocate_buffers(self) -> None:
        kv_shape = (self.max_total_tokens + 1, self.num_kv_heads, self.head_dim)
        scale_shape = (self.max_total_tokens + 1, self.num_kv_heads)
        self.k_buffer = [
            torch.zeros(kv_shape, dtype=torch.int8, device=self.device)
            for _ in range(self.num_layers)
        ]
        self.v_buffer = [
            torch.zeros(kv_shape, dtype=torch.int8, device=self.device)
            for _ in range(self.num_layers)
        ]
        self.k_scale_buffer = [
            torch.ones(scale_shape, dtype=self.scale_dtype, device=self.device)
            for _ in range(self.num_layers)
        ]
        self.v_scale_buffer = [
            torch.ones(scale_shape, dtype=self.scale_dtype, device=self.device)
            for _ in range(self.num_layers)
        ]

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
        if self.device.type == "cuda" and k.is_cuda:
            from minisgl.kernels.kv_quant import quant_and_store_kv

            quant_and_store_kv(
                k,
                v,
                loc,
                self.k_buffer[layer_id],
                self.v_buffer[layer_id],
                self.k_scale_buffer[layer_id],
                self.v_scale_buffer[layer_id],
            )
        else:
            # CPU reference path for unit tests
            loc_long = loc.long()
            k_f = k.float()
            k_scale = (k_f.abs().amax(dim=-1) / 127.0).clamp(min=1e-5)
            k_q = torch.clamp(torch.round(k_f / k_scale.unsqueeze(-1)), -127, 127).to(torch.int8)
            v_f = v.float()
            v_scale = (v_f.abs().amax(dim=-1) / 127.0).clamp(min=1e-5)
            v_q = torch.clamp(torch.round(v_f / v_scale.unsqueeze(-1)), -127, 127).to(torch.int8)
            self.k_buffer[layer_id][loc_long] = k_q
            self.v_buffer[layer_id][loc_long] = v_q
            self.k_scale_buffer[layer_id][loc_long] = k_scale.to(self.scale_dtype)
            self.v_scale_buffer[layer_id][loc_long] = v_scale.to(self.scale_dtype)

    def get_kv_scale_buffer(self, layer_id: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.k_scale_buffer[layer_id], self.v_scale_buffer[layer_id]

    def memory_bytes(self) -> int:
        if not self.k_buffer:
            return 0
        kv_bytes = self.k_buffer[0].numel() * self.k_buffer[0].element_size() * 2
        scale_bytes = self.k_scale_buffer[0].numel() * self.k_scale_buffer[0].element_size() * 2
        return (kv_bytes + scale_bytes) * self.num_layers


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
            self._cursor, self._cursor + num_tokens, dtype=torch.int32, device=self.device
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
        loc_long = loc.long()
        self.k_buffer[layer_id][loc_long] = k
        self.v_buffer[layer_id][loc_long] = v

    def get_kv_buffer(self, layer_id: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.k_buffer[layer_id], self.v_buffer[layer_id]
