"""Request lifecycle state and generation output types."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

from minisgl.config import SamplingParams


class RequestStatus(str, Enum):
    WAITING = "waiting"
    RUNNING = "running"
    FINISHED_EOS = "finished_eos"
    FINISHED_LENGTH = "finished_length"
    FINISHED_STOP = "finished_stop"
    ABORTED = "aborted"

    @property
    def is_finished(self) -> bool:
        return self in {
            RequestStatus.FINISHED_EOS,
            RequestStatus.FINISHED_LENGTH,
            RequestStatus.FINISHED_STOP,
            RequestStatus.ABORTED,
        }


@dataclass
class Request:
    """Represents a single inference request inside the scheduler."""

    req_id: str
    prompt: str
    input_ids: list[int]
    sampling_params: SamplingParams

    # Mutable runtime state
    output_ids: list[int] = field(default_factory=list)
    status: RequestStatus = RequestStatus.WAITING

    # Prefix caching & KV cache bookkeeping
    prefix_len: int = 0  # Number of prompt tokens already hit in RadixCache
    kv_indices: list[int] = field(default_factory=list)  # Physical slot indices in KVCachePool
    prefix_node: Optional[object] = None  # Pinned RadixNode while request is running
    req_pool_idx: int = -1  # Assigned row index in StaticPageTable (-1 when not running)

    @property
    def prompt_len(self) -> int:
        return len(self.input_ids)

    @property
    def total_len(self) -> int:
        return len(self.input_ids) + len(self.output_ids)

    @property
    def all_token_ids(self) -> list[int]:
        return self.input_ids + self.output_ids

    @property
    def uncached_prompt_ids(self) -> list[int]:
        """Prompt tokens that still need prefill computation."""
        return self.input_ids[self.prefix_len :]

    @property
    def last_token_id(self) -> int:
        return self.output_ids[-1] if self.output_ids else self.input_ids[-1]

    def append_token(self, token_id: int, eos_token_id: Optional[int] = None) -> None:
        self.output_ids.append(token_id)
        if not self.sampling_params.ignore_eos and eos_token_id is not None and token_id == eos_token_id:
            self.status = RequestStatus.FINISHED_EOS
        elif token_id in self.sampling_params.stop_token_ids:
            self.status = RequestStatus.FINISHED_STOP
        elif len(self.output_ids) >= self.sampling_params.max_new_tokens:
            self.status = RequestStatus.FINISHED_LENGTH


@dataclass
class GenerationOutput:
    """User-facing output for a completed request."""

    req_id: str
    prompt: str
    output_text: str
    output_ids: list[int]
    finish_reason: str
    prompt_tokens: int
    completion_tokens: int
    cached_prefix_tokens: int = 0
