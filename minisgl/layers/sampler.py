"""Token sampling layer supporting greedy, temperature, top-k, and top-p."""

from __future__ import annotations

import torch
import torch.nn as nn

from minisgl.config import SamplingParams


class Sampler(nn.Module):
    """Samples next token IDs from last-token logits."""

    def forward(
        self,
        logits: torch.Tensor,
        sampling_params_list: list[SamplingParams],
    ) -> list[int]:
        """Args:
            logits: [batch_size, vocab_size]
            sampling_params_list: per-request SamplingParams
        Returns:
            List of sampled next token IDs (length = batch_size).
        """
        if all(p.is_greedy for p in sampling_params_list):
            return logits.argmax(dim=-1).tolist()

        # TODO (Stage 1): Add temperature / top-k / top-p sampling
        raise NotImplementedError("TODO: Implement non-greedy sampling in Stage 1")
