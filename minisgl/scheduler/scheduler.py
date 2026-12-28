"""Continuous Batching Scheduler with Zero-Sync StaticPageTable.

Coordinates:
- Waiting queue (new or preempted requests awaiting prefill)
- Running queue (active requests in decode phase)
- StaticPageTable fixed-address GPU slot mapping (CUDA Graph safe, zero .item() in Decode)
- RadixCache prefix matching, reference-count locking, and LRU eviction
- PagedKVCachePool / QuantizedKVCachePool GPU-resident slot allocation & preemption
"""

from __future__ import annotations

from collections import deque
from typing import Optional

import torch

from minisgl.config import EngineConfig
from minisgl.core.batch import Batch, ForwardMode
from minisgl.core.request import Request, RequestStatus
from minisgl.memory.kv_cache import BaseKVCachePool, KVPoolOutOfMemoryError
from minisgl.memory.page_table import StaticPageTable
from minisgl.memory.radix_cache import BasePrefixCache


class Scheduler:
    """Iteration-level Continuous Batching scheduler (Prefill-first policy)."""

    def __init__(
        self,
        config: EngineConfig,
        kv_pool: BaseKVCachePool,
        prefix_cache: Optional[BasePrefixCache] = None,
        page_table: Optional[StaticPageTable] = None,
    ) -> None:
        self.config = config
        self.kv_pool = kv_pool
        self.prefix_cache = prefix_cache
        self.device = torch.device(config.device)
        self.page_table = page_table or StaticPageTable(
            max_num_reqs=config.max_num_reqs,
            max_seq_len=config.max_seq_len,
            device=self.device,
        )

        self.waiting_queue: deque[Request] = deque()
        self.running_reqs: list[Request] = []

    def add_request(self, req: Request) -> None:
        req.status = RequestStatus.WAITING
        self.waiting_queue.append(req)

    def has_unfinished_requests(self) -> bool:
        return bool(self.waiting_queue or self.running_reqs)

    def _ensure_kv_capacity(self, needed: int) -> bool:
        """Ensure at least `needed` KV slots are free, evicting from RadixCache if needed."""
        avail = self.kv_pool.available_size()
        if avail >= needed:
            return True
        if self.prefix_cache is not None:
            self.prefix_cache.evict(needed - avail)
        return self.kv_pool.available_size() >= needed

    def _schedule_prefill(self) -> Optional[Batch]:
        """Admit waiting requests into a ragged Prefill batch while capacity permits."""
        admitted: list[Request] = []
        input_ids_list: list[int] = []
        positions_list: list[int] = []
        seq_lens_list: list[int] = []
        prefix_lens_list: list[int] = []
        req_pool_ids_list: list[int] = []
        out_locs: list[torch.Tensor] = []

        while self.waiting_queue and (
            len(self.running_reqs) + len(admitted) < self.config.max_num_reqs
        ):
            req = self.waiting_queue[0]
            full_tokens = req.all_token_ids
            if not full_tokens:
                raise ValueError(f"Request {req.req_id} has empty input_ids")
            if len(full_tokens) > self.page_table.max_seq_len:
                raise ValueError(
                    f"Request {req.req_id} length ({len(full_tokens)}) exceeds "
                    f"StaticPageTable max_seq_len ({self.page_table.max_seq_len})."
                )

            # Keep at least 1 token uncached so the model always runs >= 1 step for logits.
            # Pin matched prefix BEFORE _ensure_kv_capacity so eviction cannot evict it!
            if self.prefix_cache is not None:
                matched_slots, prefix_node = self.prefix_cache.match_prefix(full_tokens[:-1])
                prefix_len = len(matched_slots)
                if prefix_node is not None:
                    self.prefix_cache.inc_lock_ref(prefix_node)
            else:
                matched_slots, prefix_node = [], None
                prefix_len = 0

            need_tokens = len(full_tokens) - prefix_len

            if not self._ensure_kv_capacity(need_tokens):
                # Roll back lock_ref before deferring or raising OOM
                if self.prefix_cache is not None and prefix_node is not None:
                    self.prefix_cache.dec_lock_ref(prefix_node)
                if admitted or self.running_reqs:
                    break  # Wait for running requests to finish & free KV slots
                raise KVPoolOutOfMemoryError(
                    f"Single request {req.req_id} needs {need_tokens} KV slots, "
                    f"exceeding pool capacity ({self.kv_pool.available_size()} available)."
                )

            # Commit admission (prefix_node is already pinned)
            self.waiting_queue.popleft()

            req_pool_idx = self.page_table.alloc_req_slot()
            new_slots = self.kv_pool.alloc(need_tokens)

            if prefix_len > 0:
                matched_gpu = torch.tensor(matched_slots, dtype=torch.int32, device=self.device)
                self.page_table.write_prefill(req_pool_idx, 0, matched_gpu)
            self.page_table.write_prefill(req_pool_idx, prefix_len, new_slots)

            req.req_pool_idx = req_pool_idx
            req.prefix_len = prefix_len
            req.prefix_node = prefix_node
            req.status = RequestStatus.RUNNING

            admitted.append(req)
            input_ids_list.extend(full_tokens[prefix_len:])
            positions_list.extend(range(prefix_len, len(full_tokens)))
            seq_lens_list.append(len(full_tokens))
            prefix_lens_list.append(prefix_len)
            req_pool_ids_list.append(req_pool_idx)
            out_locs.append(new_slots)

        if not admitted:
            return None

        self.running_reqs.extend(admitted)
        return Batch(
            reqs=admitted,
            forward_mode=ForwardMode.PREFILL,
            input_ids=torch.tensor(input_ids_list, dtype=torch.long, device=self.device),
            positions=torch.tensor(positions_list, dtype=torch.long, device=self.device),
            seq_lens=torch.tensor(seq_lens_list, dtype=torch.int32, device=self.device),
            prefix_lens=torch.tensor(prefix_lens_list, dtype=torch.int32, device=self.device),
            out_cache_loc=torch.cat(out_locs, dim=0),
            req_pool_indices=torch.tensor(req_pool_ids_list, dtype=torch.int32, device=self.device),
            page_table=self.page_table.table,
        )

    def _preempt_one_running(self) -> None:
        """Preempt the most recently admitted running request to relieve KV memory pressure."""
        victim = self.running_reqs.pop()
        kv_len = victim.total_len - 1  # Last generated token has not been fed into KV cache yet
        if self.prefix_cache is not None:
            if victim.prefix_node is not None:
                self.prefix_cache.dec_lock_ref(victim.prefix_node)
            # Only free slots exclusively allocated by victim (prefix slots stay in RadixCache)
            if kv_len > victim.prefix_len:
                excl_slots = self.page_table.table[victim.req_pool_idx, victim.prefix_len : kv_len]
                self.kv_pool.free(excl_slots)
        else:
            if kv_len > 0:
                all_slots = self.page_table.table[victim.req_pool_idx, :kv_len]
                self.kv_pool.free(all_slots)

        self.page_table.free_req_slot(victim.req_pool_idx)
        victim.req_pool_idx = -1
        victim.prefix_len = 0
        victim.prefix_node = None
        victim.status = RequestStatus.WAITING
        self.waiting_queue.appendleft(victim)

    def _schedule_decode(self) -> Optional[Batch]:
        """Schedule one Decode token for every active running request (zero GPU-CPU sync)."""
        if not self.running_reqs:
            return None

        while not self._ensure_kv_capacity(len(self.running_reqs)):
            if len(self.running_reqs) <= 1:
                raise KVPoolOutOfMemoryError(
                    "Cannot allocate even 1 KV slot for decode step."
                )
            self._preempt_one_running()

        num_reqs = len(self.running_reqs)
        new_slots = self.kv_pool.alloc(num_reqs)

        input_ids_list = [req.last_token_id for req in self.running_reqs]
        seq_lens_list = [req.total_len for req in self.running_reqs]
        positions_list = [sl - 1 for sl in seq_lens_list]
        req_pool_ids_list = [req.req_pool_idx for req in self.running_reqs]

        req_pool_indices = torch.tensor(req_pool_ids_list, dtype=torch.int32, device=self.device)
        positions = torch.tensor(positions_list, dtype=torch.long, device=self.device)
        seq_lens = torch.tensor(seq_lens_list, dtype=torch.int32, device=self.device)

        # Single vectorized GPU scatter into static page_table (zero D2H / H2D slot copy)
        self.page_table.write_decode_batch(req_pool_indices, positions, new_slots)

        return Batch(
            reqs=list(self.running_reqs),
            forward_mode=ForwardMode.DECODE,
            input_ids=torch.tensor(input_ids_list, dtype=torch.long, device=self.device),
            positions=positions,
            seq_lens=seq_lens,
            prefix_lens=seq_lens - 1,
            out_cache_loc=new_slots,
            req_pool_indices=req_pool_indices,
            page_table=self.page_table.table,
        )

    def get_next_batch(self) -> Optional[Batch]:
        """Prefill-first Continuous Batching scheduling decision."""
        if self.waiting_queue and len(self.running_reqs) < self.config.max_num_reqs:
            prefill_batch = self._schedule_prefill()
            if prefill_batch is not None:
                return prefill_batch
        return self._schedule_decode()

    def update_after_step(
        self,
        batch: Batch,
        next_token_ids: list[int],
        eos_token_id: Optional[int] = None,
    ) -> list[Request]:
        """Append sampled tokens, retire finished requests, and update RadixCache / KV pool."""
        finished: list[Request] = []
        for req, token_id in zip(batch.reqs, next_token_ids):
            req.append_token(token_id, eos_token_id=eos_token_id)
            if not req.status.is_finished and req.total_len > self.page_table.max_seq_len:
                req.status = RequestStatus.FINISHED_LENGTH
            if req.status.is_finished:
                self.running_reqs.remove(req)
                kv_len = req.total_len - 1
                slots_gpu = self.page_table.table[req.req_pool_idx, :kv_len]
                if self.prefix_cache is not None:
                    if req.prefix_node is not None:
                        self.prefix_cache.dec_lock_ref(req.prefix_node)
                        req.prefix_node = None
                    self.prefix_cache.insert(req.all_token_ids[:-1], slots_gpu)
                else:
                    self.kv_pool.free(slots_gpu)
                self.page_table.free_req_slot(req.req_pool_idx)
                req.req_pool_idx = -1
                finished.append(req)
        return finished
