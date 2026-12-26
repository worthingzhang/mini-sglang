"""Continuous Batching Scheduler (Module 2).

Coordinates:
- Waiting queue (new or preempted requests awaiting prefill)
- Running queue (active requests in decode phase)
- RadixCache prefix matching, reference-count locking, and LRU eviction
- PagedKVCachePool slot allocation, freeing, and preemption under memory pressure
"""

from __future__ import annotations

from collections import deque
from typing import Optional

import torch

from minisgl.config import EngineConfig
from minisgl.core.batch import Batch, ForwardMode
from minisgl.core.request import Request, RequestStatus
from minisgl.memory.kv_cache import BaseKVCachePool, KVPoolOutOfMemoryError
from minisgl.memory.radix_cache import BasePrefixCache


class Scheduler:
    """Iteration-level Continuous Batching scheduler (Prefill-first policy)."""

    def __init__(
        self,
        config: EngineConfig,
        kv_pool: BaseKVCachePool,
        prefix_cache: Optional[BasePrefixCache] = None,
    ) -> None:
        self.config = config
        self.kv_pool = kv_pool
        self.prefix_cache = prefix_cache
        self.device = torch.device(config.device)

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

    def _build_req_to_token(self, reqs: list[Request]) -> torch.Tensor:
        max_len = max(len(r.kv_indices) for r in reqs)
        table = torch.zeros((len(reqs), max_len), dtype=torch.long, device=self.device)
        for i, r in enumerate(reqs):
            table[i, : len(r.kv_indices)] = torch.tensor(
                r.kv_indices, dtype=torch.long, device=self.device
            )
        return table

    def _schedule_prefill(self) -> Optional[Batch]:
        """Admit waiting requests into a ragged Prefill batch while capacity permits."""
        admitted: list[Request] = []
        input_ids_list: list[int] = []
        positions_list: list[int] = []
        seq_lens_list: list[int] = []
        prefix_lens_list: list[int] = []
        out_locs: list[torch.Tensor] = []

        while self.waiting_queue and (
            len(self.running_reqs) + len(admitted) < self.config.max_num_reqs
        ):
            req = self.waiting_queue[0]
            full_tokens = req.all_token_ids
            if not full_tokens:
                raise ValueError(f"Request {req.req_id} has empty input_ids")

            # Keep at least 1 token uncached so the model always runs >= 1 step for logits
            if self.prefix_cache is not None:
                matched_slots, prefix_node = self.prefix_cache.match_prefix(full_tokens[:-1])
                prefix_len = len(matched_slots)
            else:
                matched_slots, prefix_node = [], None
                prefix_len = 0

            need_tokens = len(full_tokens) - prefix_len

            if not self._ensure_kv_capacity(need_tokens):
                if admitted or self.running_reqs:
                    break  # Wait for running requests to finish & free KV slots
                raise KVPoolOutOfMemoryError(
                    f"Single request {req.req_id} needs {need_tokens} KV slots, "
                    f"exceeding pool capacity ({self.kv_pool.available_size()} available)."
                )

            # Commit admission
            self.waiting_queue.popleft()
            if self.prefix_cache is not None and prefix_node is not None:
                self.prefix_cache.inc_lock_ref(prefix_node)

            new_slots = self.kv_pool.alloc(need_tokens)
            req.prefix_len = prefix_len
            req.prefix_node = prefix_node
            req.kv_indices = matched_slots + new_slots.detach().cpu().tolist()
            req.status = RequestStatus.RUNNING

            admitted.append(req)
            input_ids_list.extend(full_tokens[prefix_len:])
            positions_list.extend(range(prefix_len, len(full_tokens)))
            seq_lens_list.append(len(full_tokens))
            prefix_lens_list.append(prefix_len)
            out_locs.append(new_slots)

        if not admitted:
            return None

        self.running_reqs.extend(admitted)
        return Batch(
            reqs=admitted,
            forward_mode=ForwardMode.PREFILL,
            input_ids=torch.tensor(input_ids_list, dtype=torch.long, device=self.device),
            positions=torch.tensor(positions_list, dtype=torch.long, device=self.device),
            seq_lens=torch.tensor(seq_lens_list, dtype=torch.long, device=self.device),
            prefix_lens=torch.tensor(prefix_lens_list, dtype=torch.long, device=self.device),
            out_cache_loc=torch.cat(out_locs, dim=0),
            req_to_token=self._build_req_to_token(admitted),
        )

    def _preempt_one_running(self) -> None:
        """Preempt the most recently admitted running request to relieve KV memory pressure."""
        victim = self.running_reqs.pop()
        if self.prefix_cache is not None:
            if victim.prefix_node is not None:
                self.prefix_cache.dec_lock_ref(victim.prefix_node)
            # Only free slots exclusively allocated by victim (prefix slots remain owned by RadixCache)
            self.kv_pool.free(victim.kv_indices[victim.prefix_len :])
        else:
            self.kv_pool.free(victim.kv_indices)

        victim.kv_indices = []
        victim.prefix_len = 0
        victim.prefix_node = None
        victim.status = RequestStatus.WAITING
        self.waiting_queue.appendleft(victim)

    def _schedule_decode(self) -> Optional[Batch]:
        """Schedule one Decode token for every active running request (with preemption fallback)."""
        if not self.running_reqs:
            return None

        while not self._ensure_kv_capacity(len(self.running_reqs)):
            if len(self.running_reqs) <= 1:
                raise KVPoolOutOfMemoryError(
                    "Cannot allocate even 1 KV slot for decode step."
                )
            self._preempt_one_running()

        new_slots = self.kv_pool.alloc(len(self.running_reqs))
        new_slots_cpu = new_slots.detach().cpu().tolist()

        input_ids_list: list[int] = []
        positions_list: list[int] = []
        seq_lens_list: list[int] = []
        prefix_lens_list: list[int] = []

        for req, slot in zip(self.running_reqs, new_slots_cpu):
            req.kv_indices.append(slot)
            cur_len = len(req.kv_indices)
            input_ids_list.append(req.last_token_id)
            positions_list.append(cur_len - 1)
            seq_lens_list.append(cur_len)
            prefix_lens_list.append(cur_len - 1)

        return Batch(
            reqs=list(self.running_reqs),
            forward_mode=ForwardMode.DECODE,
            input_ids=torch.tensor(input_ids_list, dtype=torch.long, device=self.device),
            positions=torch.tensor(positions_list, dtype=torch.long, device=self.device),
            seq_lens=torch.tensor(seq_lens_list, dtype=torch.long, device=self.device),
            prefix_lens=torch.tensor(prefix_lens_list, dtype=torch.long, device=self.device),
            out_cache_loc=new_slots,
            req_to_token=self._build_req_to_token(self.running_reqs),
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
            if req.status.is_finished:
                self.running_reqs.remove(req)
                if self.prefix_cache is not None:
                    if req.prefix_node is not None:
                        self.prefix_cache.dec_lock_ref(req.prefix_node)
                        req.prefix_node = None
                    # The very last generated token has not been fed through the model yet,
                    # so `len(req.kv_indices) == len(req.all_token_ids) - 1`.
                    self.prefix_cache.insert(req.all_token_ids[:-1], req.kv_indices)
                else:
                    self.kv_pool.free(req.kv_indices)
                finished.append(req)
        return finished
