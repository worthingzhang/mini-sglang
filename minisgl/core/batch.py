"""Batch metadata passed from Scheduler to ModelRunner & AttentionBackend."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

import torch

from minisgl.core.request import Request


class ForwardMode(str, Enum):
    """Execution mode for a scheduled batch."""

    PREFILL = "prefill"  # Processing prompt tokens (extend)
    DECODE = "decode"  # Generating 1 token per request
    MIXED = "mixed"  # Chunked prefill + decode in one batch
    VERIFY = "verify"  # Direction D: Speculative decoding draft verification


@dataclass
class Batch:
    """Tensorized metadata for a single forward step."""

    reqs: list[Request]
    forward_mode: ForwardMode

    # Flattened 1D token inputs (ragged batching, no padding waste)
    input_ids: Optional[torch.Tensor] = None  # [num_tokens]
    positions: Optional[torch.Tensor] = None  # [num_tokens]

    # Sequence lengths & KV cache slot mappings
    seq_lens: Optional[torch.Tensor] = None  # [batch_size] total seq len including current tokens
    prefix_lens: Optional[torch.Tensor] = None  # [batch_size] already-cached prefix len
    out_cache_loc: Optional[torch.Tensor] = None  # [num_tokens] physical KV slots to write into
    req_to_token: Optional[torch.Tensor] = None  # [batch_size, max_seq_len] legacy lookup table

    # Zero-sync static page table fields (for Triton PagedAttention + CUDA Graph)
    req_pool_indices: Optional[torch.Tensor] = None  # [batch_size] int32 row indices into page_table
    page_table: Optional[torch.Tensor] = None  # [max_num_reqs + 1, max_seq_len] int32 fixed GPU addr

    # Populated during forward
    attn_metadata: dict = field(default_factory=dict)

    @property
    def batch_size(self) -> int:
        return len(self.reqs)

    @property
    def is_prefill(self) -> bool:
        return self.forward_mode == ForwardMode.PREFILL

    @property
    def is_decode(self) -> bool:
        return self.forward_mode == ForwardMode.DECODE
