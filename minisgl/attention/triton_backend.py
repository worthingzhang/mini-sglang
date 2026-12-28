"""Triton Attention Backend supporting BF16 & real INT8 on-the-fly dequantization.

CUDA Graph compatible on Decode (zero .item(), zero Python loop over batch,
fixed-address static page_table).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from minisgl.attention.base import AttentionBackend
from minisgl.core.batch import Batch
from minisgl.kernels.paged_attention import (
    paged_attention_decode,
    paged_attention_prefill,
)
from minisgl.memory.kv_cache import BaseKVCachePool


class TritonAttentionBackend(AttentionBackend):
    """High-performance Triton PagedAttention backend (BF16 & INT8 KV Cache)."""

    def __init__(self, block_n: int = 64, num_warps: int = 4) -> None:
        self.block_n = block_n
        self.num_warps = num_warps

    def init_forward_metadata(self, batch: Batch) -> None:
        """Prepare Prefill metadata once per step (Decode needs zero CPU work for CUDA Graph)."""
        if not batch.is_prefill:
            return

        assert batch.seq_lens is not None and batch.prefix_lens is not None
        # Compute host-side extend lengths once before the 36-layer loop
        seq_lens_cpu = batch.seq_lens.detach().cpu().tolist()
        prefix_lens_cpu = batch.prefix_lens.detach().cpu().tolist()
        extend_lens = [s - p for s, p in zip(seq_lens_cpu, prefix_lens_cpu)]
        has_prefix = any(p > 0 for p in prefix_lens_cpu)

        meta: dict = {
            "extend_lens": extend_lens,
            "has_prefix": has_prefix,
        }
        if has_prefix:
            assert batch.req_pool_indices is not None
            req_ids_cpu = batch.req_pool_indices.detach().cpu().tolist()
            tok_to_req: list[int] = []
            for req_idx, ext_len in zip(req_ids_cpu, extend_lens):
                tok_to_req.extend([req_idx] * ext_len)
            meta["tok_to_req"] = torch.tensor(
                tok_to_req, dtype=torch.int32, device=batch.seq_lens.device
            )
        batch.attn_metadata = meta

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
        # Fused KV write (quantizes + scatters to INT8 pool, or scatters to BF16 pool)
        kv_pool.store_kv(layer_id, batch.out_cache_loc, k, v)

        meta = batch.attn_metadata
        if not meta.get("has_prefix", False):
            # Prefix len == 0: compute causal SDPA directly on fresh BF16 q, k, v
            # (zero KV read, zero HBM dequantization!)
            outputs: list[torch.Tensor] = []
            offset = 0
            for ext_len in meta["extend_lens"]:
                q_i = q[offset : offset + ext_len].transpose(0, 1).unsqueeze(0).contiguous()
                k_i = k[offset : offset + ext_len].transpose(0, 1).unsqueeze(0)
                v_i = v[offset : offset + ext_len].transpose(0, 1).unsqueeze(0)
                num_kv_groups = q_i.shape[1] // k_i.shape[1]
                if num_kv_groups > 1:
                    k_i = k_i.repeat_interleave(num_kv_groups, dim=1)
                    v_i = v_i.repeat_interleave(num_kv_groups, dim=1)
                k_i = k_i.contiguous()
                v_i = v_i.contiguous()
                out_i = F.scaled_dot_product_attention(q_i, k_i, v_i, is_causal=True)
                outputs.append(out_i.squeeze(0).transpose(0, 1))
                offset += ext_len
            return torch.cat(outputs, dim=0)

        # Prefix len > 0 (RadixCache hit): run Triton Paged Prefill with on-the-fly SRAM dequant
        assert batch.page_table is not None and batch.positions is not None
        k_buf, v_buf = kv_pool.get_kv_buffer(layer_id)
        scales = kv_pool.get_kv_scale_buffer(layer_id)
        k_scale, v_scale = scales if scales is not None else (None, None)

        return paged_attention_prefill(
            q=q,
            k_cache=k_buf,
            v_cache=v_buf,
            page_table=batch.page_table,
            tok_to_req=meta["tok_to_req"],
            positions=batch.positions,
            k_scale_cache=k_scale,
            v_scale_cache=v_scale,
            block_n=self.block_n,
            num_warps=self.num_warps,
        )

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
        assert batch.page_table is not None
        assert batch.req_pool_indices is not None
        assert batch.seq_lens is not None

        # 1. Fused KV write (INT8 quant + scatter OR BF16 scatter)
        kv_pool.store_kv(layer_id, batch.out_cache_loc, k, v)

        # 2. Triton Decode PagedAttention (on-the-fly SRAM INT8 dequant when quantized)
        k_buf, v_buf = kv_pool.get_kv_buffer(layer_id)
        scales = kv_pool.get_kv_scale_buffer(layer_id)
        k_scale, v_scale = scales if scales is not None else (None, None)

        return paged_attention_decode(
            q=q,
            k_cache=k_buf,
            v_cache=v_buf,
            page_table=batch.page_table,
            req_pool_indices=batch.req_pool_indices,
            seq_lens=batch.seq_lens,
            k_scale_cache=k_scale,
            v_scale_cache=v_scale,
            block_n=self.block_n,
            num_warps=self.num_warps,
        )
