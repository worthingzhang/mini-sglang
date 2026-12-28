"""Unit tests for Triton fused INT8 KV quant, PagedAttention (BF16/INT8), and CUDA Graph."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from minisgl.config import AttentionBackendType, EngineConfig, KVCacheDtype, SamplingParams
from minisgl.engine.engine import MiniSGLEngine
from minisgl.kernels.kv_quant import quant_and_store_kv
from minisgl.kernels.paged_attention import (
    paged_attention_decode,
    paged_attention_decode_splitk,
    paged_attention_prefill,
)
from minisgl.memory.kv_cache import PagedKVCachePool, QuantizedKVCachePool
from minisgl.memory.page_table import StaticPageTable


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton kernels")
def test_triton_quant_and_store_kv_accuracy() -> None:
    torch.manual_seed(0)
    device = "cuda:0"
    num_tokens, num_kv_heads, head_dim = 64, 8, 128

    pool = QuantizedKVCachePool(
        num_layers=1,
        max_total_tokens=128,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        device=device,
        allocate_on_init=True,
    )
    # Deliberately shuffled non-contiguous slots
    loc = torch.randperm(128, device=device, dtype=torch.int32)[:num_tokens] + 1
    k = torch.randn(num_tokens, num_kv_heads, head_dim, dtype=torch.bfloat16, device=device) * 3.0
    v = torch.randn(num_tokens, num_kv_heads, head_dim, dtype=torch.bfloat16, device=device) * 1.5

    quant_and_store_kv(
        k, v, loc, pool.k_buffer[0], pool.v_buffer[0], pool.k_scale_buffer[0], pool.v_scale_buffer[0]
    )

    k_rec = pool.k_buffer[0][loc.long()].float() * pool.k_scale_buffer[0][loc.long()].float().unsqueeze(-1)
    v_rec = pool.v_buffer[0][loc.long()].float() * pool.v_scale_buffer[0][loc.long()].float().unsqueeze(-1)

    k_cos = F.cosine_similarity(k.float().reshape(1, -1), k_rec.reshape(1, -1)).item()
    v_cos = F.cosine_similarity(v.float().reshape(1, -1), v_rec.reshape(1, -1)).item()
    assert k_cos > 0.9995, f"K quant cos too low: {k_cos}"
    assert v_cos > 0.9995, f"V quant cos too low: {v_cos}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton kernels")
@pytest.mark.parametrize("use_int8", [False, True])
def test_triton_paged_attention_decode_matches_reference(use_int8: bool) -> None:
    torch.manual_seed(42)
    device = "cuda:0"
    batch_size = 4
    num_q_heads, num_kv_heads, head_dim = 32, 8, 128  # Exact Qwen3-8B GQA shape
    seq_lens_list = [17, 65, 130, 257]
    max_seq_len = 512

    if use_int8:
        pool = QuantizedKVCachePool(
            num_layers=1,
            max_total_tokens=1024,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            device=device,
            allocate_on_init=True,
        )
    else:
        pool = PagedKVCachePool(
            num_layers=1,
            max_total_tokens=1024,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            dtype=torch.bfloat16,
            device=device,
            allocate_on_init=True,
        )

    pt = StaticPageTable(max_num_reqs=8, max_seq_len=max_seq_len, device=device)
    q = torch.randn(batch_size, num_q_heads, head_dim, dtype=torch.bfloat16, device=device)

    req_pool_ids = []
    ref_outs = []
    for b, sl in enumerate(seq_lens_list):
        r_idx = pt.alloc_req_slot()
        req_pool_ids.append(r_idx)
        # Non-contiguous slots via random permutation
        slots = pool.alloc(sl)
        perm = torch.randperm(sl, device=device)
        slots = slots[perm]
        pt.write_prefill(r_idx, 0, slots)

        k = torch.randn(sl, num_kv_heads, head_dim, dtype=torch.bfloat16, device=device)
        v = torch.randn(sl, num_kv_heads, head_dim, dtype=torch.bfloat16, device=device)
        pool.store_kv(0, slots, k, v)

        # PyTorch FP32 reference attention
        q_ref = q[b : b + 1].float().transpose(0, 1).unsqueeze(0)  # [1, Hq, 1, D]
        k_ref = k.float().transpose(0, 1).unsqueeze(0).repeat_interleave(num_q_heads // num_kv_heads, dim=1)
        v_ref = v.float().transpose(0, 1).unsqueeze(0).repeat_interleave(num_q_heads // num_kv_heads, dim=1)
        o_ref = F.scaled_dot_product_attention(q_ref, k_ref, v_ref, is_causal=False)
        ref_outs.append(o_ref.squeeze(0).transpose(0, 1))

    ref = torch.cat(ref_outs, dim=0)  # [B, Hq, D]

    k_buf, v_buf = pool.get_kv_buffer(0)
    scales = pool.get_kv_scale_buffer(0)
    k_sc, v_sc = scales if scales is not None else (None, None)

    out = paged_attention_decode(
        q=q,
        k_cache=k_buf,
        v_cache=v_buf,
        page_table=pt.table,
        req_pool_indices=torch.tensor(req_pool_ids, dtype=torch.int32, device=device),
        seq_lens=torch.tensor(seq_lens_list, dtype=torch.int32, device=device),
        k_scale_cache=k_sc,
        v_scale_cache=v_sc,
        block_n=64,
        num_warps=4,
    )

    cos = F.cosine_similarity(ref.reshape(1, -1), out.float().reshape(1, -1)).item()
    if use_int8:
        assert cos > 0.999, f"INT8 PagedAttention cos too low: {cos}"
    else:
        assert cos > 0.9999, f"BF16 PagedAttention cos too low: {cos}"

    # Verify Split-KV (num_splits=8) matches reference with same accuracy
    out_spk = paged_attention_decode_splitk(
        q=q,
        k_cache=k_buf,
        v_cache=v_buf,
        page_table=pt.table,
        req_pool_indices=torch.tensor(req_pool_ids, dtype=torch.int32, device=device),
        seq_lens=torch.tensor(seq_lens_list, dtype=torch.int32, device=device),
        k_scale_cache=k_sc,
        v_scale_cache=v_sc,
        num_splits=8,
        block_n=64,
        num_warps=4,
    )
    cos_spk = F.cosine_similarity(ref.reshape(1, -1), out_spk.float().reshape(1, -1)).item()
    if use_int8:
        assert cos_spk > 0.999, f"INT8 Split-KV PagedAttention cos too low: {cos_spk}"
    else:
        assert cos_spk > 0.9999, f"BF16 Split-KV PagedAttention cos too low: {cos_spk}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for CUDA Graph")
def test_cuda_graph_decode_matches_eager_on_qwen3_0_6b() -> None:
    """Verify bucketed CUDA Graph (including dummy padding for bs=3 -> bucket=4) matches eager."""
    prompts = [
        "Explain PagedAttention briefly:",
        "What is 7 * 8?",
        "Name three planets in the solar system:",
    ]
    params = SamplingParams(max_new_tokens=12, temperature=0.0, ignore_eos=True)

    eager_engine = MiniSGLEngine.from_config(
        EngineConfig(
            model_path="Qwen/Qwen3-0.6B",
            dtype="bfloat16",
            device="cuda:0",
            max_num_reqs=8,
            max_total_tokens=512,
            max_seq_len=256,
            attention_backend=AttentionBackendType.TRITON,
            kv_cache_dtype=KVCacheDtype.INT8,
            enable_cuda_graph=False,
            enable_radix_cache=True,
        )
    )
    eager_outs = eager_engine.generate(prompts, params)

    graph_engine = MiniSGLEngine.from_config(
        EngineConfig(
            model_path="Qwen/Qwen3-0.6B",
            dtype="bfloat16",
            device="cuda:0",
            max_num_reqs=8,
            max_total_tokens=512,
            max_seq_len=256,
            attention_backend=AttentionBackendType.TRITON,
            kv_cache_dtype=KVCacheDtype.INT8,
            enable_cuda_graph=True,
            cuda_graph_bs=[1, 2, 4, 8],
            enable_radix_cache=True,
        )
    )
    graph_outs = graph_engine.generate(prompts, params)

    for e_out, g_out in zip(eager_outs, graph_outs):
        assert e_out.output_ids == g_out.output_ids, (
            f"CUDA Graph mismatch vs eager!\nEager: {e_out.output_ids}\nGraph: {g_out.output_ids}"
        )
