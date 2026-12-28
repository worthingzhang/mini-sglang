"""Triton PagedAttention kernels with on-the-fly SRAM/register INT8 dequantization.

Key guarantees:
1. Never materializes a full dequantized BF16/FP16 KV cache in HBM.
2. Reads non-contiguous physical KV slots via fixed-address `page_table` (CUDA Graph safe).
3. Supports both BF16/FP16 and per-token-head symmetric INT8 KV caches + GQA.
4. Uses Online Softmax across BLOCK_N tiles for numerical stability.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import triton
import triton.language as tl


@triton.jit
def paged_attention_decode_kernel(
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    k_scale_ptr,
    v_scale_ptr,
    page_table_ptr,
    req_pool_indices_ptr,
    seq_lens_ptr,
    out_ptr,
    sm_scale,
    stride_qb,
    stride_qh,
    stride_ct,
    stride_ch,
    stride_st,
    stride_pt_req,
    stride_ob,
    stride_oh,
    HEAD_DIM: tl.constexpr,
    GQA_GROUP: tl.constexpr,
    BLOCK_N: tl.constexpr,
    IS_INT8: tl.constexpr,
):
    """Decode PagedAttention kernel (1 query token per sequence).

    Grid: (batch_size, num_q_heads)
    """
    b_idx = tl.program_id(0)
    q_head = tl.program_id(1)
    kv_head = q_head // GQA_GROUP

    req_idx = tl.load(req_pool_indices_ptr + b_idx).to(tl.int64)
    seq_len = tl.load(seq_lens_ptr + b_idx)

    d_offs = tl.arange(0, HEAD_DIM)
    q_vec = tl.load(q_ptr + b_idx * stride_qb + q_head * stride_qh + d_offs).to(tl.float32)
    q_vec = q_vec * sm_scale

    m_i = -float("inf")
    l_i = 0.0
    acc = tl.zeros([HEAD_DIM], dtype=tl.float32)

    for start_n in range(0, seq_len, BLOCK_N):
        n_offs = start_n + tl.arange(0, BLOCK_N)
        mask_n = n_offs < seq_len

        slots = tl.load(
            page_table_ptr + req_idx * stride_pt_req + n_offs,
            mask=mask_n,
            other=0,
        ).to(tl.int64)

        kv_offsets = slots[:, None] * stride_ct + kv_head * stride_ch + d_offs[None, :]
        k_tile = tl.load(k_cache_ptr + kv_offsets, mask=mask_n[:, None], other=0)

        if IS_INT8:
            k_scales = tl.load(
                k_scale_ptr + slots * stride_st + kv_head,
                mask=mask_n,
                other=1.0,
            ).to(tl.float32)
            k_f32 = k_tile.to(tl.float32) * k_scales[:, None]
        else:
            k_f32 = k_tile.to(tl.float32)

        qk = tl.sum(q_vec[None, :] * k_f32, axis=1)
        qk = tl.where(mask_n, qk, -float("inf"))

        m_ij = tl.maximum(m_i, tl.max(qk, axis=0))
        safe_m_ij = tl.where(m_ij > -float("inf"), m_ij, 0.0)
        p = tl.exp(qk - safe_m_ij)
        p = tl.where(mask_n, p, 0.0)
        alpha = tl.where(m_ij > -float("inf"), tl.exp(m_i - safe_m_ij), 0.0)

        l_i = l_i * alpha + tl.sum(p, axis=0)

        v_tile = tl.load(v_cache_ptr + kv_offsets, mask=mask_n[:, None], other=0)
        if IS_INT8:
            v_scales = tl.load(
                v_scale_ptr + slots * stride_st + kv_head,
                mask=mask_n,
                other=1.0,
            ).to(tl.float32)
            v_f32 = v_tile.to(tl.float32) * v_scales[:, None]
        else:
            v_f32 = v_tile.to(tl.float32)

        acc = acc * alpha + tl.sum(p[:, None] * v_f32, axis=0)
        m_i = m_ij

    out_vec = tl.where(l_i > 0.0, acc / l_i, 0.0).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + b_idx * stride_ob + q_head * stride_oh + d_offs, out_vec)


@triton.jit
def paged_attention_prefill_kernel(
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    k_scale_ptr,
    v_scale_ptr,
    page_table_ptr,
    tok_to_req_ptr,
    positions_ptr,
    out_ptr,
    sm_scale,
    stride_qt,
    stride_qh,
    stride_ct,
    stride_ch,
    stride_st,
    stride_pt_req,
    stride_ot,
    stride_oh,
    HEAD_DIM: tl.constexpr,
    GQA_GROUP: tl.constexpr,
    BLOCK_N: tl.constexpr,
    IS_INT8: tl.constexpr,
):
    """Causal Paged Prefill/Extend Attention with on-the-fly INT8 dequantization.

    Used when prefix_len > 0 (RadixCache hit) so historical INT8 prefix KV is never
    dequantized into HBM.
    Grid: (num_extend_tokens, num_q_heads)
    """
    tok_idx = tl.program_id(0)
    q_head = tl.program_id(1)
    kv_head = q_head // GQA_GROUP

    req_idx = tl.load(tok_to_req_ptr + tok_idx).to(tl.int64)
    q_pos = tl.load(positions_ptr + tok_idx)
    kv_len = q_pos + 1  # Causal: attend to [0 .. q_pos]

    d_offs = tl.arange(0, HEAD_DIM)
    q_vec = tl.load(q_ptr + tok_idx * stride_qt + q_head * stride_qh + d_offs).to(tl.float32)
    q_vec = q_vec * sm_scale

    m_i = -float("inf")
    l_i = 0.0
    acc = tl.zeros([HEAD_DIM], dtype=tl.float32)

    for start_n in range(0, kv_len, BLOCK_N):
        n_offs = start_n + tl.arange(0, BLOCK_N)
        mask_n = n_offs < kv_len

        slots = tl.load(
            page_table_ptr + req_idx * stride_pt_req + n_offs,
            mask=mask_n,
            other=0,
        ).to(tl.int64)

        kv_offsets = slots[:, None] * stride_ct + kv_head * stride_ch + d_offs[None, :]
        k_tile = tl.load(k_cache_ptr + kv_offsets, mask=mask_n[:, None], other=0)

        if IS_INT8:
            k_scales = tl.load(
                k_scale_ptr + slots * stride_st + kv_head,
                mask=mask_n,
                other=1.0,
            ).to(tl.float32)
            k_f32 = k_tile.to(tl.float32) * k_scales[:, None]
        else:
            k_f32 = k_tile.to(tl.float32)

        qk = tl.sum(q_vec[None, :] * k_f32, axis=1)
        qk = tl.where(mask_n, qk, -float("inf"))

        m_ij = tl.maximum(m_i, tl.max(qk, axis=0))
        safe_m_ij = tl.where(m_ij > -float("inf"), m_ij, 0.0)
        p = tl.exp(qk - safe_m_ij)
        p = tl.where(mask_n, p, 0.0)
        alpha = tl.where(m_ij > -float("inf"), tl.exp(m_i - safe_m_ij), 0.0)

        l_i = l_i * alpha + tl.sum(p, axis=0)

        v_tile = tl.load(v_cache_ptr + kv_offsets, mask=mask_n[:, None], other=0)
        if IS_INT8:
            v_scales = tl.load(
                v_scale_ptr + slots * stride_st + kv_head,
                mask=mask_n,
                other=1.0,
            ).to(tl.float32)
            v_f32 = v_tile.to(tl.float32) * v_scales[:, None]
        else:
            v_f32 = v_tile.to(tl.float32)

        acc = acc * alpha + tl.sum(p[:, None] * v_f32, axis=0)
        m_i = m_ij

    out_vec = tl.where(l_i > 0.0, acc / l_i, 0.0).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + tok_idx * stride_ot + q_head * stride_oh + d_offs, out_vec)


def paged_attention_decode(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    page_table: torch.Tensor,
    req_pool_indices: torch.Tensor,
    seq_lens: torch.Tensor,
    k_scale_cache: Optional[torch.Tensor] = None,
    v_scale_cache: Optional[torch.Tensor] = None,
    block_n: int = 64,
    num_warps: int = 4,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Launch Triton Decode PagedAttention (BF16 or INT8 on-the-fly dequant)."""
    batch_size, num_q_heads, head_dim = q.shape
    num_kv_heads = k_cache.shape[1]
    gqa_group = num_q_heads // num_kv_heads
    is_int8 = k_cache.dtype == torch.int8

    if out is None:
        out = torch.empty_like(q)

    sm_scale = 1.0 / math.sqrt(head_dim)
    k_sc = k_scale_cache if is_int8 else k_cache
    v_sc = v_scale_cache if is_int8 else v_cache
    stride_st = k_scale_cache.stride(0) if is_int8 and k_scale_cache is not None else 0

    grid = (batch_size, num_q_heads)
    paged_attention_decode_kernel[grid](
        q,
        k_cache,
        v_cache,
        k_sc,
        v_sc,
        page_table,
        req_pool_indices,
        seq_lens,
        out,
        sm_scale,
        q.stride(0),
        q.stride(1),
        k_cache.stride(0),
        k_cache.stride(1),
        stride_st,
        page_table.stride(0),
        out.stride(0),
        out.stride(1),
        HEAD_DIM=head_dim,
        GQA_GROUP=gqa_group,
        BLOCK_N=block_n,
        IS_INT8=is_int8,
        num_warps=num_warps,
    )
    return out


def paged_attention_prefill(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    page_table: torch.Tensor,
    tok_to_req: torch.Tensor,
    positions: torch.Tensor,
    k_scale_cache: Optional[torch.Tensor] = None,
    v_scale_cache: Optional[torch.Tensor] = None,
    block_n: int = 64,
    num_warps: int = 4,
) -> torch.Tensor:
    """Launch Triton Causal Paged Prefill/Extend Attention (supports INT8 on-the-fly dequant)."""
    num_tokens, num_q_heads, head_dim = q.shape
    num_kv_heads = k_cache.shape[1]
    gqa_group = num_q_heads // num_kv_heads
    is_int8 = k_cache.dtype == torch.int8

    out = torch.empty_like(q)
    sm_scale = 1.0 / math.sqrt(head_dim)
    k_sc = k_scale_cache if is_int8 else k_cache
    v_sc = v_scale_cache if is_int8 else v_cache
    stride_st = k_scale_cache.stride(0) if is_int8 and k_scale_cache is not None else 0

    grid = (num_tokens, num_q_heads)
    paged_attention_prefill_kernel[grid](
        q,
        k_cache,
        v_cache,
        k_sc,
        v_sc,
        page_table,
        tok_to_req,
        positions,
        out,
        sm_scale,
        q.stride(0),
        q.stride(1),
        k_cache.stride(0),
        k_cache.stride(1),
        stride_st,
        page_table.stride(0),
        out.stride(0),
        out.stride(1),
        HEAD_DIM=head_dim,
        GQA_GROUP=gqa_group,
        BLOCK_N=block_n,
        IS_INT8=is_int8,
        num_warps=num_warps,
    )
    return out


@triton.jit
def paged_attention_decode_splitk_stage1_kernel(
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    k_scale_ptr,
    v_scale_ptr,
    page_table_ptr,
    req_pool_indices_ptr,
    seq_lens_ptr,
    mid_out_ptr,
    mid_lse_ptr,
    sm_scale,
    stride_qb,
    stride_qh,
    stride_ct,
    stride_ch,
    stride_st,
    stride_pt_req,
    stride_mb,
    stride_mh,
    stride_ms,
    stride_lb,
    stride_lh,
    HEAD_DIM: tl.constexpr,
    GQA_GROUP: tl.constexpr,
    BLOCK_N: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    IS_INT8: tl.constexpr,
):
    """Split-KV Stage 1: partitions sequence length across NUM_SPLITS CTAs to saturate SMs
    at small batch sizes (e.g., B=1..4 on 128-SM RTX 4090).

    Grid: (batch_size, num_q_heads, NUM_SPLITS)
    """
    b_idx = tl.program_id(0)
    q_head = tl.program_id(1)
    split_id = tl.program_id(2)
    kv_head = q_head // GQA_GROUP

    req_idx = tl.load(req_pool_indices_ptr + b_idx).to(tl.int64)
    seq_len = tl.load(seq_lens_ptr + b_idx)

    # Partition [0, seq_len) evenly across NUM_SPLITS aligned to BLOCK_N
    num_blocks = (seq_len + BLOCK_N - 1) // BLOCK_N
    blocks_per_split = (num_blocks + NUM_SPLITS - 1) // NUM_SPLITS
    start_block = split_id * blocks_per_split
    end_block = tl.minimum(start_block + blocks_per_split, num_blocks)

    d_offs = tl.arange(0, HEAD_DIM)
    if start_block >= end_block:
        tl.store(mid_lse_ptr + b_idx * stride_lb + q_head * stride_lh + split_id, -float("inf"))
        tl.store(
            mid_out_ptr + b_idx * stride_mb + q_head * stride_mh + split_id * stride_ms + d_offs,
            tl.zeros([HEAD_DIM], dtype=tl.float32),
        )
        return

    q_vec = tl.load(q_ptr + b_idx * stride_qb + q_head * stride_qh + d_offs).to(tl.float32)
    q_vec = q_vec * sm_scale

    m_i = -float("inf")
    l_i = 0.0
    acc = tl.zeros([HEAD_DIM], dtype=tl.float32)

    for blk in range(start_block, end_block):
        start_n = blk * BLOCK_N
        n_offs = start_n + tl.arange(0, BLOCK_N)
        mask_n = n_offs < seq_len

        slots = tl.load(
            page_table_ptr + req_idx * stride_pt_req + n_offs,
            mask=mask_n,
            other=0,
        ).to(tl.int64)

        kv_offsets = slots[:, None] * stride_ct + kv_head * stride_ch + d_offs[None, :]
        k_tile = tl.load(k_cache_ptr + kv_offsets, mask=mask_n[:, None], other=0)
        if IS_INT8:
            k_scales = tl.load(
                k_scale_ptr + slots * stride_st + kv_head, mask=mask_n, other=1.0
            ).to(tl.float32)
            k_f32 = k_tile.to(tl.float32) * k_scales[:, None]
        else:
            k_f32 = k_tile.to(tl.float32)

        qk = tl.sum(q_vec[None, :] * k_f32, axis=1)
        qk = tl.where(mask_n, qk, -float("inf"))

        m_ij = tl.maximum(m_i, tl.max(qk, axis=0))
        safe_m_ij = tl.where(m_ij > -float("inf"), m_ij, 0.0)
        p = tl.where(mask_n, tl.exp(qk - safe_m_ij), 0.0)
        alpha = tl.where(m_ij > -float("inf"), tl.exp(m_i - safe_m_ij), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=0)

        v_tile = tl.load(v_cache_ptr + kv_offsets, mask=mask_n[:, None], other=0)
        if IS_INT8:
            v_scales = tl.load(
                v_scale_ptr + slots * stride_st + kv_head, mask=mask_n, other=1.0
            ).to(tl.float32)
            v_f32 = v_tile.to(tl.float32) * v_scales[:, None]
        else:
            v_f32 = v_tile.to(tl.float32)

        acc = acc * alpha + tl.sum(p[:, None] * v_f32, axis=0)
        m_i = m_ij

    lse = m_i + tl.log(tl.maximum(l_i, 1e-20))
    out_split = tl.where(l_i > 0.0, acc / l_i, 0.0)
    tl.store(mid_lse_ptr + b_idx * stride_lb + q_head * stride_lh + split_id, lse)
    tl.store(
        mid_out_ptr + b_idx * stride_mb + q_head * stride_mh + split_id * stride_ms + d_offs,
        out_split,
    )


@triton.jit
def paged_attention_decode_splitk_reduce_kernel(
    mid_out_ptr,
    mid_lse_ptr,
    out_ptr,
    stride_mb,
    stride_mh,
    stride_ms,
    stride_lb,
    stride_lh,
    stride_ob,
    stride_oh,
    HEAD_DIM: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
):
    """Split-KV Stage 2: exact log-sum-exp reduction across NUM_SPLITS partial results."""
    b_idx = tl.program_id(0)
    q_head = tl.program_id(1)
    d_offs = tl.arange(0, HEAD_DIM)
    s_offs = tl.arange(0, NUM_SPLITS)

    lse = tl.load(mid_lse_ptr + b_idx * stride_lb + q_head * stride_lh + s_offs)
    max_lse = tl.max(lse, axis=0)
    safe_max = tl.where(max_lse > -float("inf"), max_lse, 0.0)
    weights = tl.where(lse > -float("inf"), tl.exp(lse - safe_max), 0.0)
    denom = tl.sum(weights, axis=0)

    mid_offsets = (
        b_idx * stride_mb
        + q_head * stride_mh
        + s_offs[:, None] * stride_ms
        + d_offs[None, :]
    )
    mid_vals = tl.load(mid_out_ptr + mid_offsets)
    acc = tl.sum(weights[:, None] * mid_vals, axis=0)
    out_vec = tl.where(denom > 0.0, acc / denom, 0.0).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + b_idx * stride_ob + q_head * stride_oh + d_offs, out_vec)


def paged_attention_decode_splitk(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    page_table: torch.Tensor,
    req_pool_indices: torch.Tensor,
    seq_lens: torch.Tensor,
    k_scale_cache: Optional[torch.Tensor] = None,
    v_scale_cache: Optional[torch.Tensor] = None,
    num_splits: int = 8,
    block_n: int = 64,
    num_warps: int = 4,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Two-stage Split-KV Triton Decode PagedAttention (BF16 & INT8 on-the-fly dequant)."""
    batch_size, num_q_heads, head_dim = q.shape
    num_kv_heads = k_cache.shape[1]
    gqa_group = num_q_heads // num_kv_heads
    is_int8 = k_cache.dtype == torch.int8

    if out is None:
        out = torch.empty_like(q)
    mid_out = torch.empty(
        (batch_size, num_q_heads, num_splits, head_dim), dtype=torch.float32, device=q.device
    )
    mid_lse = torch.empty(
        (batch_size, num_q_heads, num_splits), dtype=torch.float32, device=q.device
    )

    sm_scale = 1.0 / math.sqrt(head_dim)
    k_sc = k_scale_cache if is_int8 else k_cache
    v_sc = v_scale_cache if is_int8 else v_cache
    stride_st = k_scale_cache.stride(0) if is_int8 and k_scale_cache is not None else 0

    paged_attention_decode_splitk_stage1_kernel[(batch_size, num_q_heads, num_splits)](
        q,
        k_cache,
        v_cache,
        k_sc,
        v_sc,
        page_table,
        req_pool_indices,
        seq_lens,
        mid_out,
        mid_lse,
        sm_scale,
        q.stride(0),
        q.stride(1),
        k_cache.stride(0),
        k_cache.stride(1),
        stride_st,
        page_table.stride(0),
        mid_out.stride(0),
        mid_out.stride(1),
        mid_out.stride(2),
        mid_lse.stride(0),
        mid_lse.stride(1),
        HEAD_DIM=head_dim,
        GQA_GROUP=gqa_group,
        BLOCK_N=block_n,
        NUM_SPLITS=num_splits,
        IS_INT8=is_int8,
        num_warps=num_warps,
    )
    paged_attention_decode_splitk_reduce_kernel[(batch_size, num_q_heads)](
        mid_out,
        mid_lse,
        out,
        mid_out.stride(0),
        mid_out.stride(1),
        mid_out.stride(2),
        mid_lse.stride(0),
        mid_lse.stride(1),
        out.stride(0),
        out.stride(1),
        HEAD_DIM=head_dim,
        NUM_SPLITS=num_splits,
        num_warps=2,
    )
    return out
