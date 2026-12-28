"""Triton fused KV Cache write & INT8 per-token-head quantization kernels."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def quant_and_store_kv_kernel(
    k_ptr,
    v_ptr,
    loc_ptr,
    k_cache_ptr,
    v_cache_ptr,
    k_scale_ptr,
    v_scale_ptr,
    stride_kt,
    stride_kh,
    stride_vt,
    stride_vh,
    stride_ct,
    stride_ch,
    stride_st,
    HEAD_DIM: tl.constexpr,
):
    """Fused per-token-head symmetric INT8 quantization + non-contiguous KV scatter.

    Grid: (num_tokens, num_kv_heads)
    Each program quantizes one [HEAD_DIM] vector for K and one for V in registers,
    writing int8 payloads + fp16 scales directly to physical slot `loc[tok_idx]`.
    """
    tok_idx = tl.program_id(0)
    head_idx = tl.program_id(1)

    slot = tl.load(loc_ptr + tok_idx).to(tl.int64)
    d_offs = tl.arange(0, HEAD_DIM)

    # --- Quantize & store K ---
    k_vec = tl.load(k_ptr + tok_idx * stride_kt + head_idx * stride_kh + d_offs).to(tl.float32)
    k_amax = tl.max(tl.abs(k_vec), axis=0)
    # Clamp >= 1e-5 so FP16 scale never underflows to 0.0 (FP16 min subnormal ~5.96e-8)
    k_scale = tl.maximum(k_amax / 127.0, 1e-5)
    k_scaled = k_vec / k_scale
    # Round-to-nearest portable in Triton
    k_rounded = tl.where(k_scaled >= 0.0, tl.floor(k_scaled + 0.5), tl.ceil(k_scaled - 0.5))
    k_q = tl.minimum(tl.maximum(k_rounded, -127.0), 127.0).to(tl.int8)

    tl.store(k_cache_ptr + slot * stride_ct + head_idx * stride_ch + d_offs, k_q)
    tl.store(k_scale_ptr + slot * stride_st + head_idx, k_scale.to(tl.float16))

    # --- Quantize & store V ---
    v_vec = tl.load(v_ptr + tok_idx * stride_vt + head_idx * stride_vh + d_offs).to(tl.float32)
    v_amax = tl.max(tl.abs(v_vec), axis=0)
    v_scale = tl.maximum(v_amax / 127.0, 1e-5)
    v_scaled = v_vec / v_scale
    v_rounded = tl.where(v_scaled >= 0.0, tl.floor(v_scaled + 0.5), tl.ceil(v_scaled - 0.5))
    v_q = tl.minimum(tl.maximum(v_rounded, -127.0), 127.0).to(tl.int8)

    tl.store(v_cache_ptr + slot * stride_ct + head_idx * stride_ch + d_offs, v_q)
    tl.store(v_scale_ptr + slot * stride_st + head_idx, v_scale.to(tl.float16))


@triton.jit
def store_kv_bf16_kernel(
    k_ptr,
    v_ptr,
    loc_ptr,
    k_cache_ptr,
    v_cache_ptr,
    stride_kt,
    stride_kh,
    stride_vt,
    stride_vh,
    stride_ct,
    stride_ch,
    HEAD_DIM: tl.constexpr,
):
    """Fused BF16/FP16 non-contiguous KV scatter (CUDA Graph friendly, zero int64 cast)."""
    tok_idx = tl.program_id(0)
    head_idx = tl.program_id(1)

    slot = tl.load(loc_ptr + tok_idx).to(tl.int64)
    d_offs = tl.arange(0, HEAD_DIM)

    k_vec = tl.load(k_ptr + tok_idx * stride_kt + head_idx * stride_kh + d_offs)
    v_vec = tl.load(v_ptr + tok_idx * stride_vt + head_idx * stride_vh + d_offs)

    tl.store(k_cache_ptr + slot * stride_ct + head_idx * stride_ch + d_offs, k_vec)
    tl.store(v_cache_ptr + slot * stride_ct + head_idx * stride_ch + d_offs, v_vec)


def quant_and_store_kv(
    k: torch.Tensor,
    v: torch.Tensor,
    loc: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k_scale_cache: torch.Tensor,
    v_scale_cache: torch.Tensor,
) -> None:
    """Launch fused INT8 quantization + physical slot scatter kernel."""
    num_tokens, num_kv_heads, head_dim = k.shape
    if num_tokens == 0:
        return
    grid = (num_tokens, num_kv_heads)
    quant_and_store_kv_kernel[grid](
        k,
        v,
        loc,
        k_cache,
        v_cache,
        k_scale_cache,
        v_scale_cache,
        k.stride(0),
        k.stride(1),
        v.stride(0),
        v.stride(1),
        k_cache.stride(0),
        k_cache.stride(1),
        k_scale_cache.stride(0),
        HEAD_DIM=head_dim,
        num_warps=4,
    )


def store_kv_bf16(
    k: torch.Tensor,
    v: torch.Tensor,
    loc: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
) -> None:
    """Launch fused BF16/FP16 physical slot scatter kernel."""
    num_tokens, num_kv_heads, head_dim = k.shape
    if num_tokens == 0:
        return
    grid = (num_tokens, num_kv_heads)
    store_kv_bf16_kernel[grid](
        k,
        v,
        loc,
        k_cache,
        v_cache,
        k.stride(0),
        k.stride(1),
        v.stride(0),
        v.stride(1),
        k_cache.stride(0),
        k_cache.stride(1),
        HEAD_DIM=head_dim,
        num_warps=4,
    )
