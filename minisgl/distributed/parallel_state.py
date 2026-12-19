"""Distributed / Tensor Parallelism state management.

Direction C extension point:
Defaults cleanly to TP=1 on a single GPU. When scaling to 2/4/8 GPUs on this
machine, initialize `torch.distributed` process groups here and call
`tensor_model_parallel_all_reduce` inside `RowParallelLinear`.
"""

from __future__ import annotations

import torch
import torch.distributed as dist

from minisgl.config import ParallelConfig


class ParallelState:
    """Global holder for TP/DP process groups."""

    _tp_size: int = 1
    _tp_rank: int = 0
    _tp_group: dist.ProcessGroup | None = None

    @classmethod
    def initialize(cls, config: ParallelConfig) -> None:
        cls._tp_size = config.tp_size
        cls._tp_rank = config.tp_rank
        if config.tp_size > 1:
            if not dist.is_initialized():
                raise RuntimeError(
                    "torch.distributed must be initialized before setting tp_size > 1"
                )
            cls._tp_group = dist.group.WORLD

    @classmethod
    def tp_size(cls) -> int:
        return cls._tp_size

    @classmethod
    def tp_rank(cls) -> int:
        return cls._tp_rank

    @classmethod
    def all_reduce(cls, tensor: torch.Tensor) -> torch.Tensor:
        if cls._tp_size == 1:
            return tensor
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM, group=cls._tp_group)
        return tensor
