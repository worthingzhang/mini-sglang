"""Rotary Position Embedding (RoPE) matching HuggingFace Qwen3 numerics."""

from __future__ import annotations

import torch
import torch.nn as nn


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


class RotaryEmbedding(nn.Module):
    """NeoX-style RoPE supporting ragged 1D position indices."""

    def __init__(
        self,
        head_dim: int,
        max_position_embeddings: int = 40960,
        rope_theta: float = 1_000_000.0,
    ) -> None:
        super().__init__()
        self.head_dim = head_dim
        self.max_position_embeddings = max_position_embeddings
        self.rope_theta = rope_theta

        inv_freq = 1.0 / (
            rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def _apply(self, fn):
        """Preserve `inv_freq` in float32 even when `model.to(dtype=bfloat16)` is called."""
        super()._apply(fn)
        if self.inv_freq.dtype != torch.float32:
            self.inv_freq = 1.0 / (
                self.rope_theta
                ** (
                    torch.arange(0, self.head_dim, 2, dtype=torch.float32, device=self.inv_freq.device)
                    / self.head_dim
                )
            )
        return self

    def forward(
        self,
        positions: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply RoPE in-place-style to ragged Q and K.

        Args:
            positions: [num_tokens] integer position IDs
            q: [num_tokens, num_heads, head_dim]
            k: [num_tokens, num_kv_heads, head_dim]
        """
        # Compute freqs in fp32 then cast cos/sin to q.dtype (matches HF Qwen3RotaryEmbedding)
        freqs = torch.outer(positions.to(torch.float32), self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = emb.cos().to(q.dtype).unsqueeze(1)  # [num_tokens, 1, head_dim]
        sin = emb.sin().to(q.dtype).unsqueeze(1)

        q_embed = (q * cos) + (_rotate_half(q) * sin)
        k_embed = (k * cos) + (_rotate_half(k) * sin)
        return q_embed, k_embed
