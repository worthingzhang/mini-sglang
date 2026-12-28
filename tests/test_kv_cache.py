"""Unit tests for GPU-resident PagedKVCachePool & QuantizedKVCachePool."""

import pytest
import torch

from minisgl.memory import KVPoolOutOfMemoryError, PagedKVCachePool, QuantizedKVCachePool


def _make_pool(capacity: int = 16) -> PagedKVCachePool:
    return PagedKVCachePool(
        num_layers=2,
        max_total_tokens=capacity,
        num_kv_heads=4,
        head_dim=8,
        dtype=torch.float32,
        device="cpu",
        allocate_on_init=True,
    )


def test_alloc_free_and_non_contiguous_reuse() -> None:
    pool = _make_pool(capacity=8)
    assert pool.available_size() == 8
    assert pool.used_size() == 0

    # Slot 0 is reserved as dummy padding slot; alloc returns slots in [1..8]
    s1 = pool.alloc(3)
    s2 = pool.alloc(3)
    s3 = pool.alloc(2)
    assert pool.available_size() == 0
    assert s1.dtype == torch.int32
    assert (s1 >= 1).all() and (s1 <= 8).all()

    # Free selectively to create fragmented reuse
    freed = [int(s1[1]), int(s2[1]), int(s2[2])]
    pool.free(freed)
    assert pool.available_size() == 3

    s4 = pool.alloc(3)
    assert set(s4.tolist()) == set(freed)
    assert pool.available_size() == 0

    pool.free(s1[[0, 2]])
    pool.free(s2[[0]])
    pool.free(s3)
    pool.free(s4)
    assert pool.available_size() == 8
    assert pool.used_size() == 0


def test_atomic_oom_does_not_corrupt_pool() -> None:
    pool = _make_pool(capacity=4)
    _ = pool.alloc(2)
    assert pool.available_size() == 2

    with pytest.raises(KVPoolOutOfMemoryError):
        pool.alloc(3)

    assert pool.available_size() == 2
    assert pool.used_size() == 2


def test_double_free_and_out_of_bounds_rejected() -> None:
    pool = _make_pool(capacity=4)
    slots = pool.alloc(2)

    with pytest.raises(ValueError, match="out of bounds"):
        pool.free([0])  # Slot 0 is reserved dummy slot

    with pytest.raises(ValueError, match="out of bounds"):
        pool.free([99])

    pool.free(slots)
    with pytest.raises(ValueError, match="Double-free"):
        pool.free(slots)

    s2 = pool.alloc(2)
    with pytest.raises(ValueError, match="Double-free"):
        pool.free([int(s2[0]), int(s2[0])])
    assert pool.used_size() == 2


def test_zero_alloc_and_empty_free_are_noops() -> None:
    pool = _make_pool(capacity=4)
    empty = pool.alloc(0)
    assert empty.numel() == 0
    assert pool.available_size() == 4

    pool.free([])
    pool.free(empty)
    assert pool.available_size() == 4


def test_store_and_gather_non_contiguous_kv() -> None:
    pool = _make_pool(capacity=8)
    s1 = pool.alloc(2)
    mid = pool.alloc(3)
    _ = pool.alloc(3)
    pool.free([int(s1[0]), int(mid[2])])

    loc = pool.alloc(2)
    k = torch.randn(2, 4, 8)
    v = torch.randn(2, 4, 8)
    pool.store_kv(layer_id=1, loc=loc, k=k, v=v)

    k_buf, v_buf = pool.get_kv_buffer(layer_id=1)
    assert torch.equal(k_buf[loc.long()], k)
    assert torch.equal(v_buf[loc.long()], v)


def test_quantized_kv_pool_memory_halved() -> None:
    bf16_pool = PagedKVCachePool(
        num_layers=4,
        max_total_tokens=256,
        num_kv_heads=8,
        head_dim=128,
        dtype=torch.bfloat16,
        device="cpu",
        allocate_on_init=True,
    )
    int8_pool = QuantizedKVCachePool(
        num_layers=4,
        max_total_tokens=256,
        num_kv_heads=8,
        head_dim=128,
        device="cpu",
        allocate_on_init=True,
    )
    assert int8_pool.is_quantized
    assert int8_pool.k_buffer[0].dtype == torch.int8
    assert int8_pool.k_scale_buffer[0].dtype == torch.float16
    ratio = bf16_pool.memory_bytes() / int8_pool.memory_bytes()
    assert 1.95 < ratio < 2.0
