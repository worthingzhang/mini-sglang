"""Unit tests for PagedKVCachePool (Module 1)."""

import pytest
import torch

from minisgl.memory import KVPoolOutOfMemoryError, PagedKVCachePool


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

    s1 = pool.alloc(3)  # [0, 1, 2]
    s2 = pool.alloc(3)  # [3, 4, 5]
    s3 = pool.alloc(2)  # [6, 7]
    assert pool.available_size() == 0

    # Free middle and start selectively to create fragmented free slots
    pool.free([1, 4, 5])
    assert pool.available_size() == 3

    s4 = pool.alloc(3)
    assert s4.tolist() == [1, 4, 5]
    assert pool.available_size() == 0

    # Free everything and verify full recovery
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

    # Pool state must remain completely intact after failed alloc
    assert pool.available_size() == 2
    assert pool.used_size() == 2


def test_double_free_and_out_of_bounds_rejected() -> None:
    pool = _make_pool(capacity=4)
    slots = pool.alloc(2)

    with pytest.raises(ValueError, match="out of bounds"):
        pool.free([99])

    pool.free(slots)
    with pytest.raises(ValueError, match="Double-free"):
        pool.free(slots)

    # Duplicate inside same free() call must also fail atomically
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
    _ = pool.alloc(2)
    mid = pool.alloc(3)  # [2, 3, 4]
    _ = pool.alloc(3)
    pool.free([0, 4])

    loc = pool.alloc(2)  # [0, 4] (non-contiguous)
    k = torch.randn(2, 4, 8)
    v = torch.randn(2, 4, 8)
    pool.store_kv(layer_id=1, loc=loc, k=k, v=v)

    k_buf, v_buf = pool.get_kv_buffer(layer_id=1)
    assert torch.equal(k_buf[loc], k)
    assert torch.equal(v_buf[loc], v)
    # Keep mid reference alive to silence unused var
    assert mid.numel() == 3
