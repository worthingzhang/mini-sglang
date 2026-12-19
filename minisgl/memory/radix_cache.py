"""Prefix caching abstraction and RadixAttention tree skeleton."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import time
from typing import Optional

import torch

from minisgl.memory.kv_cache import BaseKVCachePool


@dataclass
class RadixNode:
    """A node in the Radix Tree storing a compressed sequence of token IDs."""

    key: list[int] = field(default_factory=list)
    value: Optional[torch.Tensor] = None  # Physical KV slot indices for `key`
    parent: Optional[RadixNode] = None
    children: dict[int, RadixNode] = field(default_factory=dict)  # first_token_id -> child
    lock_ref: int = 0  # Reference count of active requests using this node
    last_access_time: float = field(default_factory=time.monotonic)


class BasePrefixCache(ABC):
    """Abstract interface for KV prefix reuse."""

    @abstractmethod
    def match_prefix(self, token_ids: list[int]) -> tuple[list[int], RadixNode]:
        """Find longest cached prefix. Returns (matched_kv_indices, last_matched_node)."""

    @abstractmethod
    def insert(self, token_ids: list[int], kv_indices: torch.Tensor) -> int:
        """Insert a token sequence and its KV slots into the tree. Returns newly inserted count."""

    @abstractmethod
    def evict(self, num_tokens: int) -> int:
        """Evict up to `num_tokens` unlocked leaf slots (LRU). Returns evicted token count."""


class RadixCache(BasePrefixCache):
    """RadixAttention prefix tree (SGLang core feature)."""

    def __init__(self, kv_pool: BaseKVCachePool) -> None:
        self.kv_pool = kv_pool
        self.root = RadixNode()
        self.root.lock_ref = 1  # Root is never evicted

    def match_prefix(self, token_ids: list[int]) -> tuple[list[int], RadixNode]:
        # TODO (Stage 1 - Core): Walk tree, split edge if partial match, update LRU timestamp
        raise NotImplementedError("TODO: Implement RadixCache.match_prefix in Stage 1")

    def insert(self, token_ids: list[int], kv_indices: torch.Tensor) -> int:
        # TODO (Stage 1 - Core): Insert token_ids -> kv_indices, handle edge splitting
        raise NotImplementedError("TODO: Implement RadixCache.insert in Stage 1")

    def evict(self, num_tokens: int) -> int:
        # TODO (Stage 1 - Core): LRU eviction of unlocked leaf nodes, freeing slots in kv_pool
        raise NotImplementedError("TODO: Implement RadixCache.evict in Stage 1")

    def inc_lock_ref(self, node: RadixNode) -> None:
        """Pin path from `node` to root so active requests are not evicted."""
        curr: Optional[RadixNode] = node
        while curr is not None and curr is not self.root:
            curr.lock_ref += 1
            curr = curr.parent

    def dec_lock_ref(self, node: RadixNode) -> None:
        """Unpin path from `node` to root when a request finishes."""
        curr: Optional[RadixNode] = node
        while curr is not None and curr is not self.root:
            curr.lock_ref = max(0, curr.lock_ref - 1)
            curr = curr.parent
