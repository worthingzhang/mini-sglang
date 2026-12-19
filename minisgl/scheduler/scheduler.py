"""Continuous Batching Scheduler skeleton.

Coordinates:
- Waiting queue (new requests awaiting prefill)
- Running queue (active requests in decode phase)
- RadixCache prefix matching & eviction
- KV Cache slot allocation & freeing
"""

from __future__ import annotations

from collections import deque
from typing import Optional

from minisgl.config import EngineConfig
from minisgl.core.batch import Batch, ForwardMode
from minisgl.core.request import Request, RequestStatus
from minisgl.memory.kv_cache import BaseKVCachePool
from minisgl.memory.radix_cache import BasePrefixCache


class Scheduler:
    """Iteration-level Continuous Batching scheduler."""

    def __init__(
        self,
        config: EngineConfig,
        kv_pool: BaseKVCachePool,
        prefix_cache: Optional[BasePrefixCache] = None,
    ) -> None:
        self.config = config
        self.kv_pool = kv_pool
        self.prefix_cache = prefix_cache

        self.waiting_queue: deque[Request] = deque()
        self.running_reqs: list[Request] = []

    def add_request(self, req: Request) -> None:
        req.status = RequestStatus.WAITING
        self.waiting_queue.append(req)

    def has_unfinished_requests(self) -> bool:
        return bool(self.waiting_queue or self.running_reqs)

    def get_next_batch(self) -> Optional[Batch]:
        """Decide whether to schedule a Prefill batch or a Decode batch for the next step.

        Policy (Stage 1):
        - Prefill-first if waiting_queue is non-empty and memory allows;
        - Otherwise schedule Decode batch for all running_reqs.
        """
        # TODO (Stage 1 - Core): Implement prefill-first / continuous batching schedule
        raise NotImplementedError("TODO: Implement Scheduler.get_next_batch in Stage 1")

    def update_after_step(
        self,
        batch: Batch,
        next_token_ids: list[int],
        eos_token_id: Optional[int] = None,
    ) -> list[Request]:
        """Append sampled tokens, handle finished requests, and return completed ones."""
        # TODO (Stage 1 - Core): Update req states, insert into RadixCache / free KV slots
        raise NotImplementedError("TODO: Implement Scheduler.update_after_step in Stage 1")
