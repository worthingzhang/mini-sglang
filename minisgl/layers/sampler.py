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

        sampled: list[int] = []
        for i, params in enumerate(sampling_params_list):
            row = logits[i].float()
            if params.is_greedy:
                sampled.append(int(row.argmax().item()))
                continue

            row = row / params.temperature
            if params.top_k > 0 and params.top_k < row.shape[-1]:
                topk_vals, _ = torch.topk(row, params.top_k)
                row = row.masked_fill(row < topk_vals[-1], float("-inf"))

            probs = torch.softmax(row, dim=-1)
            if params.top_p < 1.0:
                sorted_probs, sorted_indices = torch.sort(probs, descending=True)
                cum_probs = torch.cumsum(sorted_probs, dim=-1)
                remove_mask = (cum_probs - sorted_probs) > params.top_p
                sorted_probs = sorted_probs.masked_fill(remove_mask, 0.0)
                sorted_probs = sorted_probs / sorted_probs.sum()
                next_idx = torch.multinomial(sorted_probs, num_samples=1)
                sampled.append(int(sorted_indices[next_idx].item()))
            else:
                next_tok = torch.multinomial(probs, num_samples=1)
                sampled.append(int(next_tok.item()))

        return sampled
