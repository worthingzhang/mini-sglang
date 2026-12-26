"""RadixAttention Prefix Cache (Module 3).

Implements a compressed Radix Tree over token sequences mapping prefixes to
physical KV cache slot indices, with reference-count locking and LRU leaf eviction.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import heapq
import time
from typing import Optional

import torch

from minisgl.memory.kv_cache import BaseKVCachePool


def _common_prefix_len(a: list[int], b: list[int]) -> int:
    limit = min(len(a), len(b))
    i = 0
    while i < limit and a[i] == b[i]:
        i += 1
    return i


@dataclass
class RadixNode:
    """A node in the Radix Tree storing a compressed sequence of token IDs."""

    key: list[int] = field(default_factory=list)
    value: list[int] = field(default_factory=list)  # Physical KV slot indices for `key`
    parent: Optional[RadixNode] = None
    children: dict[int, RadixNode] = field(default_factory=dict)  # first_token_id -> child
    lock_ref: int = 0  # Active request reference count (locked nodes cannot be evicted)
    last_access_time: float = field(default_factory=time.monotonic)


class BasePrefixCache(ABC):
    """Abstract interface for KV prefix reuse."""

    @abstractmethod
    def match_prefix(self, token_ids: list[int]) -> tuple[list[int], RadixNode]:
        """Find longest cached prefix. Returns (matched_kv_indices, last_matched_node)."""

    @abstractmethod
    def insert(self, token_ids: list[int], kv_indices: torch.Tensor | list[int]) -> int:
        """Insert a token sequence and its KV slots into the tree. Returns newly cached count."""

    @abstractmethod
    def evict(self, num_tokens: int) -> int:
        """Evict up to `num_tokens` unlocked leaf slots (LRU). Returns evicted token count."""

    @abstractmethod
    def inc_lock_ref(self, node: RadixNode) -> None:
        """Pin path from `node` to root so active requests are not evicted."""

    @abstractmethod
    def dec_lock_ref(self, node: RadixNode) -> None:
        """Unpin path from `node` to root when a request finishes."""


class RadixCache(BasePrefixCache):
    """RadixAttention prefix tree (SGLang core feature)."""

    def __init__(self, kv_pool: BaseKVCachePool) -> None:
        self.kv_pool = kv_pool
        self.root = RadixNode()
        self.root.lock_ref = 1  # Root is never evicted

    def _split_node(self, child: RadixNode, split_len: int) -> RadixNode:
        """Split `child` at `split_len`, preserving parent/children links and `lock_ref`."""
        assert 0 < split_len < len(child.key)
        assert child.parent is not None

        new_mid = RadixNode(
            key=child.key[:split_len],
            value=child.value[:split_len],
            parent=child.parent,
            lock_ref=child.lock_ref,
            last_access_time=child.last_access_time,
        )
        child.parent.children[new_mid.key[0]] = new_mid

        child.key = child.key[split_len:]
        child.value = child.value[split_len:]
        child.parent = new_mid
        new_mid.children[child.key[0]] = child
        return new_mid

    def match_prefix(self, token_ids: list[int]) -> tuple[list[int], RadixNode]:
        """Find the longest cached prefix of `token_ids` and update LRU timestamps."""
        if not token_ids:
            return [], self.root

        now = time.monotonic()
        node = self.root
        matched_slots: list[int] = []
        idx = 0
        total = len(token_ids)

        while idx < total and token_ids[idx] in node.children:
            child = node.children[token_ids[idx]]
            prefix_len = _common_prefix_len(child.key, token_ids[idx:])
            if prefix_len < len(child.key):
                child = self._split_node(child, prefix_len)

            child.last_access_time = now
            matched_slots.extend(child.value)
            idx += len(child.key)
            node = child

        return matched_slots, node

    def insert(self, token_ids: list[int], kv_indices: torch.Tensor | list[int]) -> int:
        """Insert `(token_ids, kv_indices)` into the Radix Tree.

        If part of `token_ids` already exists in the tree with different physical slots
        (e.g. from concurrent requests), duplicate newly-allocated slots are freed back
        to `kv_pool` so zero KV slots leak.
        """
        if isinstance(kv_indices, torch.Tensor):
            slots = kv_indices.detach().cpu().tolist()
        else:
            slots = list(kv_indices)

        if len(token_ids) != len(slots):
            raise ValueError(
                f"token_ids length ({len(token_ids)}) != kv_indices length ({len(slots)})"
            )
        if not token_ids:
            return 0

        now = time.monotonic()
        node = self.root
        idx = 0
        total = len(token_ids)
        duplicate_slots_to_free: list[int] = []

        while idx < total and token_ids[idx] in node.children:
            child = node.children[token_ids[idx]]
            prefix_len = _common_prefix_len(child.key, token_ids[idx:])
            if prefix_len < len(child.key):
                child = self._split_node(child, prefix_len)

            # Free any caller slots that duplicate already-cached tree slots
            for existing_slot, caller_slot in zip(child.value, slots[idx : idx + prefix_len]):
                if caller_slot != existing_slot:
                    duplicate_slots_to_free.append(caller_slot)

            child.last_access_time = now
            idx += prefix_len
            node = child

        if duplicate_slots_to_free:
            self.kv_pool.free(duplicate_slots_to_free)

        if idx < total:
            new_node = RadixNode(
                key=list(token_ids[idx:]),
                value=slots[idx:],
                parent=node,
                last_access_time=now,
            )
            node.children[new_node.key[0]] = new_node
            return len(new_node.key)

        return 0

    def evict(self, num_tokens: int) -> int:
        """Evict unlocked leaf nodes in LRU order until at least `num_tokens` are freed."""
        if num_tokens <= 0:
            return 0

        # Gather all currently unlocked leaves
        leaves: list[tuple[float, int, RadixNode]] = []
        stack = list(self.root.children.values())
        while stack:
            curr = stack.pop()
            if not curr.children:
                if curr.lock_ref == 0:
                    heapq.heappush(leaves, (curr.last_access_time, id(curr), curr))
            else:
                stack.extend(curr.children.values())

        evicted = 0
        while evicted < num_tokens and leaves:
            _, _, leaf = heapq.heappop(leaves)
            if leaf.lock_ref > 0 or leaf.children:
                continue

            self.kv_pool.free(leaf.value)
            evicted += len(leaf.value)

            parent = leaf.parent
            if parent is not None:
                parent.children.pop(leaf.key[0], None)
                if parent is not self.root and parent.lock_ref == 0 and not parent.children:
                    heapq.heappush(leaves, (parent.last_access_time, id(parent), parent))

        return evicted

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
            if curr.lock_ref <= 0:
                raise RuntimeError("dec_lock_ref called on node with lock_ref == 0")
            curr.lock_ref -= 1
            curr = curr.parent

    def total_cached_tokens(self) -> int:
        """Total number of token slots currently stored in the Radix Tree."""
        total = 0
        stack = list(self.root.children.values())
        while stack:
            curr = stack.pop()
            total += len(curr.value)
            stack.extend(curr.children.values())
        return total
