"""Linear layers with Tensor Parallelism hooks (Direction C)."""

from __future__ import annotations

import torch
import torch.nn as nn

from minisgl.distributed.parallel_state import ParallelState


class ColumnParallelLinear(nn.Module):
    """Linear layer split along output dimension when TP > 1."""

    def __init__(self, in_features: int, out_features: int, bias: bool = False) -> None:
        super().__init__()
        tp_size = ParallelState.tp_size()
        assert out_features % tp_size == 0, "out_features must be divisible by tp_size"
        self.linear = nn.Linear(in_features, out_features // tp_size, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


class RowParallelLinear(nn.Module):
    """Linear layer split along input dimension, followed by AllReduce when TP > 1."""

    def __init__(self, in_features: int, out_features: int, bias: bool = False) -> None:
        super().__init__()
        tp_size = ParallelState.tp_size()
        assert in_features % tp_size == 0, "in_features must be divisible by tp_size"
        self.linear = nn.Linear(in_features // tp_size, out_features, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.linear(x)
        return ParallelState.all_reduce(out)
