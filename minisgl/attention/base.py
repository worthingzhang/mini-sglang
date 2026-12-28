"""Pluggable Attention Backend abstraction.

Direction A extension point:
Implement `TritonAttentionBackend` or `FlashInferBackend` as subclasses of
`AttentionBackend` without modifying model or scheduler code.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch
import torch.nn.functional as F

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
    """Reference PyTorch SDPA backend for correctness verification."""

    def forward_prefill(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer_id: int,
        batch: Batch,
        kv_pool: BaseKVCachePool,
    ) -> torch.Tensor:
        assert batch.out_cache_loc is not None
        assert batch.seq_lens is not None and batch.prefix_lens is not None

        kv_pool.store_kv(layer_id, batch.out_cache_loc, k, v)
        k_buf, v_buf = kv_pool.get_kv_buffer(layer_id)

        outputs: list[torch.Tensor] = []
        offset = 0
        for i in range(batch.batch_size):
            seq_len = int(batch.seq_lens[i].item())
            prefix_len = int(batch.prefix_lens[i].item())
            extend_len = seq_len - prefix_len

            q_i = q[offset : offset + extend_len].transpose(0, 1).unsqueeze(0).contiguous()
            if batch.page_table is not None and batch.req_pool_indices is not None:
                req_idx = int(batch.req_pool_indices[i].item())
                slots = batch.page_table[req_idx, :seq_len].long()
            else:
                assert batch.req_to_token is not None
                slots = batch.req_to_token[i, :seq_len].long()
            k_i = k_buf[slots].transpose(0, 1).unsqueeze(0)
            v_i = v_buf[slots].transpose(0, 1).unsqueeze(0)

            # Match HF repeat_kv before SDPA so PyTorch selects the exact same kernel path
            num_kv_groups = q_i.shape[1] // k_i.shape[1]
            if num_kv_groups > 1:
                k_i = k_i.repeat_interleave(num_kv_groups, dim=1)
                v_i = v_i.repeat_interleave(num_kv_groups, dim=1)
            k_i = k_i.contiguous()
            v_i = v_i.contiguous()

            if prefix_len == 0:
                out_i = F.scaled_dot_product_attention(
                    q_i, k_i, v_i, is_causal=True
                )
            else:
                q_pos = torch.arange(prefix_len, seq_len, device=q.device)[:, None]
                k_pos = torch.arange(0, seq_len, device=q.device)[None, :]
                attn_mask = k_pos <= q_pos
                out_i = F.scaled_dot_product_attention(
                    q_i, k_i, v_i, attn_mask=attn_mask, is_causal=False
                )

            outputs.append(out_i.squeeze(0).transpose(0, 1))
            offset += extend_len

        return torch.cat(outputs, dim=0)

    def forward_decode(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer_id: int,
        batch: Batch,
        kv_pool: BaseKVCachePool,
    ) -> torch.Tensor:
        assert batch.out_cache_loc is not None
        assert batch.seq_lens is not None

        kv_pool.store_kv(layer_id, batch.out_cache_loc, k, v)
        k_buf, v_buf = kv_pool.get_kv_buffer(layer_id)

        outputs: list[torch.Tensor] = []
        for i in range(batch.batch_size):
            seq_len = int(batch.seq_lens[i].item())
            q_i = q[i : i + 1].transpose(0, 1).unsqueeze(0).contiguous()
            if batch.page_table is not None and batch.req_pool_indices is not None:
                req_idx = int(batch.req_pool_indices[i].item())
                slots = batch.page_table[req_idx, :seq_len].long()
            else:
                assert batch.req_to_token is not None
                slots = batch.req_to_token[i, :seq_len].long()
            k_i = k_buf[slots].transpose(0, 1).unsqueeze(0)
            v_i = v_buf[slots].transpose(0, 1).unsqueeze(0)

            num_kv_groups = q_i.shape[1] // k_i.shape[1]
            if num_kv_groups > 1:
                k_i = k_i.repeat_interleave(num_kv_groups, dim=1)
                v_i = v_i.repeat_interleave(num_kv_groups, dim=1)
            k_i = k_i.contiguous()
            v_i = v_i.contiguous()

            out_i = F.scaled_dot_product_attention(
                q_i, k_i, v_i, is_causal=False
            )
            outputs.append(out_i.squeeze(0).transpose(0, 1))

        return torch.cat(outputs, dim=0)


def create_attention_backend(backend_type: AttentionBackendType) -> AttentionBackend:
    """Factory for instantiating the configured attention backend."""
    if backend_type == AttentionBackendType.TORCH_SDPA:
        return TorchSDPABackend()
    if backend_type == AttentionBackendType.TRITON:
        from minisgl.attention.triton_backend import TritonAttentionBackend

        return TritonAttentionBackend()
    raise NotImplementedError(
        f"Attention backend '{backend_type.value}' is not implemented yet."
    )
