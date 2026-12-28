"""Static fixed-address Page Table for zero-sync GPU scheduling and CUDA Graph compatibility."""

from __future__ import annotations

import torch


class StaticPageTable:
    """Pre-allocated GPU page table mapping (req_pool_idx, logical_pos) -> physical KV slot.

    Shape: [max_num_reqs + 1, max_seq_len], dtype=torch.int32.
    Row `dummy_row_idx = max_num_reqs` is permanently reserved for CUDA Graph padding
    and points to dummy physical KV slot 0.
    """

    def __init__(
        self,
        max_num_reqs: int,
        max_seq_len: int,
        device: torch.device | str,
    ) -> None:
        self.max_num_reqs = max_num_reqs
        self.max_seq_len = max_seq_len
        self.device = torch.device(device)
        self.dummy_row_idx = max_num_reqs

        # Fixed-address GPU tensor; row `dummy_row_idx` stays all zeros (dummy slot 0)
        self.table = torch.zeros(
            (max_num_reqs + 1, max_seq_len),
            dtype=torch.int32,
            device=self.device,
        )
        self._free_rows: list[int] = list(range(max_num_reqs - 1, -1, -1))
        self._active_rows: set[int] = set()

    def alloc_req_slot(self) -> int:
        if not self._free_rows:
            raise RuntimeError(
                f"StaticPageTable exhausted: max_num_reqs={self.max_num_reqs}"
            )
        row = self._free_rows.pop()
        self._active_rows.add(row)
        return row

    def free_req_slot(self, req_pool_idx: int) -> None:
        if not (0 <= req_pool_idx < self.max_num_reqs):
            raise ValueError(f"Invalid req_pool_idx: {req_pool_idx}")
        if req_pool_idx not in self._active_rows:
            raise ValueError(f"StaticPageTable row {req_pool_idx} is already free")
        self._active_rows.remove(req_pool_idx)
        self._free_rows.append(req_pool_idx)

    def write_prefill(
        self,
        req_pool_idx: int,
        start_pos: int,
        slots: torch.Tensor,
    ) -> None:
        """In-place GPU copy of physical slot indices for a prefill request."""
        n = slots.numel()
        if n == 0:
            return
        end_pos = start_pos + n
        if end_pos > self.max_seq_len:
            raise ValueError(
                f"Sequence length {end_pos} exceeds StaticPageTable max_seq_len={self.max_seq_len}"
            )
        self.table[req_pool_idx, start_pos:end_pos].copy_(slots.to(torch.int32))

    def write_decode_batch(
        self,
        req_pool_indices: torch.Tensor,
        positions: torch.Tensor,
        slots: torch.Tensor,
    ) -> None:
        """Vectorized in-place GPU scatter for a decode batch (zero CPU-GPU sync)."""
        self.table[req_pool_indices.long(), positions.long()] = slots.to(torch.int32)
