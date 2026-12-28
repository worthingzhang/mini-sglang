"""Phase 1 Regression Tests.

Each test reproduces a real correctness bug found during Phase 1 code audit
and is verified to FAIL on the pre-fix baseline before applying the fix.
"""

from __future__ import annotations

import pytest
import torch

from minisgl.config import AttentionBackendType, EngineConfig, SamplingParams
from minisgl.core.request import Request, RequestStatus
from minisgl.memory.kv_cache import KVPoolOutOfMemoryError, PagedKVCachePool, QuantizedKVCachePool
from minisgl.memory.page_table import StaticPageTable
from minisgl.memory.radix_cache import RadixCache
from minisgl.scheduler.scheduler import Scheduler


def _make_cpu_scheduler(
    max_total_tokens: int,
    max_num_reqs: int = 4,
    max_seq_len: int = 32,
    enable_radix: bool = True,
) -> tuple[Scheduler, PagedKVCachePool, RadixCache | None]:
    cfg = EngineConfig(
        model_path="dummy",
        device="cpu",
        max_num_reqs=max_num_reqs,
        max_total_tokens=max_total_tokens,
        max_seq_len=max_seq_len,
        enable_radix_cache=enable_radix,
    )
    pool = PagedKVCachePool(
        num_layers=1,
        max_total_tokens=max_total_tokens,
        num_kv_heads=2,
        head_dim=4,
        dtype=torch.float32,
        device="cpu",
        allocate_on_init=False,
    )
    radix = RadixCache(kv_pool=pool) if enable_radix else None
    sched = Scheduler(config=cfg, kv_pool=pool, prefix_cache=radix)
    return sched, pool, radix


def test_bug1_prefill_matched_prefix_must_not_be_evicted_before_lock() -> None:
    """Bug #1: match_prefix() followed by _ensure_kv_capacity() before inc_lock_ref()
    evicts the just-matched prefix node under tight KV capacity, causing slot aliasing
    and KV cache corruption.
    """
    # Pool capacity = 6 slots.
    # Cached prefix [1, 2, 3, 4] occupies 4 slots (lock_ref=0). Only 2 slots are free.
    sched, pool, radix = _make_cpu_scheduler(max_total_tokens=6, enable_radix=True)
    assert radix is not None

    s_cached = pool.alloc(4)
    radix.insert([1, 2, 3, 4], s_cached)
    assert pool.available_size() == 2

    # New request shares prefix [1, 2, 3, 4] and has 3 uncached tokens [5, 6, 7].
    # Total needed = 4 (prefix, MUST stay pinned) + 3 (new) = 7 > 6 capacity!
    # Correct behavior: pin prefix -> capacity check fails (only 2 free, cannot evict pinned prefix!)
    # -> roll back lock_ref -> raise KVPoolOutOfMemoryError (since running_reqs is empty).
    # Buggy behavior: evicts the matched prefix [1,2,3,4], allocates its slots as new_slots,
    # and admits req with aliased/corrupted slots!
    req = Request("r-oom", "", [1, 2, 3, 4, 5, 6, 7], SamplingParams(max_new_tokens=1, ignore_eos=True))
    sched.add_request(req)

    with pytest.raises(KVPoolOutOfMemoryError):
        sched.get_next_batch()

    # After OOM rollback: prefix node must still be intact AND unlocked (lock_ref == 0)!
    matched_after, node_after = radix.match_prefix([1, 2, 3, 4])
    assert len(matched_after) == 4
    assert node_after.lock_ref == 0
    assert pool.available_size() == 2


def test_bug1_deferred_prefill_rolls_back_lock_ref_and_reschedules_cleanly() -> None:
    """Bug #1b: When a running request exists and a waiting request hits a cached prefix
    but lacks capacity for its suffix, it must defer, roll back lock_ref, and later
    reschedule cleanly once the running request finishes.
    """
    # Pool capacity = 8 slots.
    # Cached prefix [1, 2, 3, 4] uses 4 slots.
    # Running req r_run (len 2, max_new_tokens=2) uses 2 slots at Prefill -> 2 free slots left.
    sched, pool, radix = _make_cpu_scheduler(max_total_tokens=8, max_num_reqs=4, enable_radix=True)
    assert radix is not None

    s_prefix = pool.alloc(4)
    radix.insert([1, 2, 3, 4], s_prefix)

    r_run = Request("r-run", "", [90, 91], SamplingParams(max_new_tokens=2, ignore_eos=True))
    sched.add_request(r_run)
    b1 = sched.get_next_batch()
    assert b1 is not None and [r.req_id for r in b1.reqs] == ["r-run"]
    sched.update_after_step(b1, [92])  # Prefill complete (1 token generated, still running)
    assert pool.available_size() == 2

    # Waiting request shares prefix [1, 2, 3, 4] and needs 3 new slots [5, 6, 7].
    # Only 2 free slots, and prefix is pinned -> must NOT evict prefix; must defer r_wait!
    r_wait = Request("r-wait", "", [1, 2, 3, 4, 5, 6, 7], SamplingParams(max_new_tokens=1, ignore_eos=True))
    sched.add_request(r_wait)
    b2 = sched.get_next_batch()
    # Must fall back to decoding r_run instead of admitting r_wait with evicted prefix!
    assert b2 is not None and [r.req_id for r in b2.reqs] == ["r-run"]
    assert len(sched.waiting_queue) == 1

    # Verify prefix lock_ref was rolled back to 0 when r_wait deferred
    _, prefix_node = radix.match_prefix([1, 2, 3, 4])
    assert prefix_node.lock_ref == 0

    # Finish r_run -> its 3 tokens are inserted into RadixCache (evictable!).
    # Now r_wait can evict r_run's 3 cached tokens (while keeping its own pinned prefix [1,2,3,4])
    # giving 1 + 3 = 4 >= 3 free slots, and admit cleanly with ZERO slot aliasing!
    sched.update_after_step(b2, [93])
    b3 = sched.get_next_batch()
    assert b3 is not None and [r.req_id for r in b3.reqs] == ["r-wait"]
    assert r_wait.prefix_len == 4
    used_slots = sched.page_table.table[r_wait.req_pool_idx, :7].tolist()
    assert len(set(used_slots)) == 7, f"Slot aliasing detected: {used_slots}"

    sched.update_after_step(b3, [99])
    radix.evict(100)
    assert pool.available_size() == 8


def test_bug2_prefill_exceeding_max_seq_len_does_not_leak_resources() -> None:
    """Bug #2a: A prompt longer than StaticPageTable.max_seq_len must fail BEFORE
    allocating KV slots, page table row, or pinning RadixCache lock_ref.
    """
    sched, pool, radix = _make_cpu_scheduler(max_total_tokens=16, max_seq_len=4, enable_radix=True)
    assert radix is not None

    s_pre = pool.alloc(2)
    radix.insert([1, 2], s_pre)
    avail_before = pool.available_size()
    free_rows_before = len(sched.page_table._free_rows)

    too_long = Request("r-long", "", [1, 2, 3, 4, 5], SamplingParams(max_new_tokens=1))
    sched.add_request(too_long)

    with pytest.raises(ValueError, match="max_seq_len"):
        sched.get_next_batch()

    assert pool.available_size() == avail_before
    assert len(sched.page_table._free_rows) == free_rows_before
    _, node = radix.match_prefix([1, 2])
    assert node.lock_ref == 0


def test_bug2_decode_respects_max_seq_len_without_oob_write() -> None:
    """Bug #2b: A request whose decode length reaches max_seq_len must finish cleanly
    (FINISHED_LENGTH) instead of indexing StaticPageTable out of bounds.
    """
    sched, pool, _ = _make_cpu_scheduler(max_total_tokens=16, max_seq_len=4, enable_radix=False)
    # Prompt len = 3, max_new_tokens = 10 -> can only decode up to total_len = 4 (1 prefill + 1 decode)
    req = Request("r-cap", "", [10, 20, 30], SamplingParams(max_new_tokens=10, ignore_eos=True))
    sched.add_request(req)

    # Prefill writes positions 0, 1, 2 -> generates token 1 (total_len = 4)
    b1 = sched.get_next_batch()
    assert b1 is not None
    done1 = sched.update_after_step(b1, [40])
    assert done1 == []

    # Decode step writes position 3 -> generates token 2 (total_len = 5 -> hits max_seq_len=4 cap!)
    b2 = sched.get_next_batch()
    assert b2 is not None
    done2 = sched.update_after_step(b2, [50])
    assert len(done2) == 1
    assert req.status == RequestStatus.FINISHED_LENGTH
    assert not sched.has_unfinished_requests()
    assert pool.available_size() == 16


def test_bug2_page_table_double_free_rejected() -> None:
    """Bug #2c: StaticPageTable.free_req_slot must reject freeing an already-free row."""
    pt = StaticPageTable(max_num_reqs=2, max_seq_len=8, device="cpu")
    r0 = pt.alloc_req_slot()
    pt.free_req_slot(r0)
    with pytest.raises(ValueError, match="already free"):
        pt.free_req_slot(r0)


def test_bug3_int8_fp16_scale_never_underflows_to_zero() -> None:
    """Bug #3: QuantizedKVCachePool with FP16 scales must not underflow scale to 0.0
    on all-zero or tiny-magnitude vectors.
    """
    pool = QuantizedKVCachePool(
        num_layers=1,
        max_total_tokens=8,
        num_kv_heads=2,
        head_dim=8,
        device="cpu",
        scale_dtype=torch.float16,
        allocate_on_init=True,
    )
    loc = pool.alloc(2)
    k = torch.zeros(2, 2, 8, dtype=torch.bfloat16)
    v = torch.full((2, 2, 8), 1e-6, dtype=torch.bfloat16)
    pool.store_kv(0, loc, k, v)

    k_sc, v_sc = pool.get_kv_scale_buffer(0)
    assert (k_sc[loc.long()] > 0).all(), f"K FP16 scale underflowed to zero: {k_sc[loc.long()]}"
    assert (v_sc[loc.long()] > 0).all(), f"V FP16 scale underflowed to zero: {v_sc[loc.long()]}"
