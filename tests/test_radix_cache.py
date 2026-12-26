"""Unit tests for RadixCache (Module 3)."""

import time
import torch

from minisgl.memory import PagedKVCachePool, RadixCache


def _make_pool_and_cache(capacity: int = 32) -> tuple[PagedKVCachePool, RadixCache]:
    pool = PagedKVCachePool(
        num_layers=1,
        max_total_tokens=capacity,
        num_kv_heads=2,
        head_dim=4,
        dtype=torch.float32,
        device="cpu",
        allocate_on_init=False,
    )
    return pool, RadixCache(kv_pool=pool)


def test_insert_and_exact_or_partial_prefix_match() -> None:
    pool, cache = _make_pool_and_cache(32)

    s1 = pool.alloc(5)
    inserted = cache.insert([10, 20, 30, 40, 50], s1)
    assert inserted == 5
    assert cache.total_cached_tokens() == 5

    # Partial match triggers edge split at length 3
    matched, node = cache.match_prefix([10, 20, 30, 99, 100])
    assert matched == s1[:3].tolist()
    assert node.key == [10, 20, 30]
    assert 40 in node.children

    # Insert second branch sharing prefix [10, 20, 30]
    s2_new = pool.alloc(2)
    full_s2 = matched + s2_new.tolist()
    inserted2 = cache.insert([10, 20, 30, 99, 100], full_s2)
    assert inserted2 == 2
    assert cache.total_cached_tokens() == 7  # 3 shared + 2 branch A + 2 branch B


def test_concurrent_duplicate_insert_frees_duplicate_slots() -> None:
    pool, cache = _make_pool_and_cache(16)

    # Request A and Request B both prefilled [1, 2, 3] concurrently with distinct slots
    s_a = pool.alloc(3)
    s_b = pool.alloc(3)
    assert pool.available_size() == 10

    cache.insert([1, 2, 3], s_a)
    inserted_b = cache.insert([1, 2, 3], s_b)
    assert inserted_b == 0
    # s_b's 3 duplicate slots MUST have been freed back to kv_pool (zero leak)
    assert pool.available_size() == 13
    assert cache.total_cached_tokens() == 3


def test_lock_ref_protects_active_nodes_and_lru_evicts_cascading() -> None:
    pool, cache = _make_pool_and_cache(16)

    # Branch 1 (older): [1, 2, 3] -> [4, 5]
    s1 = pool.alloc(5)
    cache.insert([1, 2, 3, 4, 5], s1)
    time.sleep(0.002)

    # Branch 2 (newer): [1, 2, 3] -> [6, 7]
    matched, node_prefix = cache.match_prefix([1, 2, 3, 6, 7])
    s2_tail = pool.alloc(2)
    cache.insert([1, 2, 3, 6, 7], matched + s2_tail.tolist())

    # Lock Branch 1's leaf so only Branch 2 can be evicted
    _, leaf1 = cache.match_prefix([1, 2, 3, 4, 5])
    cache.inc_lock_ref(leaf1)

    evicted = cache.evict(10)
    # Only Branch 2's tail [6, 7] (2 tokens) should be evicted; [1,2,3] & [4,5] are locked!
    assert evicted == 2
    assert cache.total_cached_tokens() == 5

    # Unlock Branch 1 -> now evicting 5 tokens should cascade from [4,5] up to [1,2,3]
    cache.dec_lock_ref(leaf1)
    evicted2 = cache.evict(5)
    assert evicted2 == 5
    assert cache.total_cached_tokens() == 0
    assert pool.available_size() == 16
