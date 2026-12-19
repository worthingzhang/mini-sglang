"""Smoke tests verifying the project skeleton and core data structures."""

import pytest
import torch

from minisgl import (
    AttentionBackendType,
    EngineConfig,
    KVCacheDtype,
    ParallelConfig,
    SamplingParams,
)
from minisgl.attention import create_attention_backend
from minisgl.core import Batch, ForwardMode, Request, RequestStatus
from minisgl.layers import ColumnParallelLinear, RowParallelLinear, Sampler
from minisgl.memory import PagedKVCachePool, RadixCache


def test_config_validation() -> None:
    cfg = EngineConfig(model_path="Qwen/Qwen3-0.6B")
    assert cfg.attention_backend == AttentionBackendType.TORCH_SDPA
    assert cfg.kv_cache_dtype == KVCacheDtype.AUTO
    assert cfg.parallel.tp_size == 1

    with pytest.raises(ValueError):
        ParallelConfig(tp_size=0)
    with pytest.raises(ValueError):
        SamplingParams(temperature=-0.1)


def test_request_lifecycle() -> None:
    req = Request(
        req_id="req-1",
        prompt="Hello",
        input_ids=[1, 2, 3],
        sampling_params=SamplingParams(max_new_tokens=2),
    )
    assert req.status == RequestStatus.WAITING
    assert req.prompt_len == 3

    req.status = RequestStatus.RUNNING
    req.append_token(4, eos_token_id=99)
    assert not req.status.is_finished
    assert req.total_len == 4

    req.append_token(5, eos_token_id=99)
    assert req.status == RequestStatus.FINISHED_LENGTH


def test_sampler_greedy() -> None:
    sampler = Sampler()
    logits = torch.tensor([[0.1, 2.5, -1.0], [3.0, 0.2, 1.1]])
    tokens = sampler(logits, [SamplingParams(temperature=0.0), SamplingParams(temperature=0.0)])
    assert tokens == [1, 0]


def test_batch_and_parallel_linear_tp1() -> None:
    req = Request("r1", "hi", [10, 20], SamplingParams())
    batch = Batch(reqs=[req], forward_mode=ForwardMode.PREFILL)
    assert batch.is_prefill
    assert batch.batch_size == 1

    col = ColumnParallelLinear(16, 32)
    row = RowParallelLinear(32, 16)
    x = torch.randn(2, 16)
    assert row(col(x)).shape == (2, 16)


def test_memory_and_backend_wiring() -> None:
    pool = PagedKVCachePool(
        num_layers=2,
        max_total_tokens=64,
        num_kv_heads=4,
        head_dim=16,
        dtype=torch.float16,
        device="cpu",
    )
    assert pool.available_size() == 64

    radix = RadixCache(kv_pool=pool)
    assert radix.root.lock_ref == 1

    backend = create_attention_backend(AttentionBackendType.TORCH_SDPA)
    assert backend is not None
