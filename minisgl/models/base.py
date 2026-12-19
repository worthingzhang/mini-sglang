"""Abstract base class for causal language models in Mini-SGLang."""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch
import torch.nn as nn

from minisgl.attention.base import AttentionBackend
from minisgl.core.batch import Batch
from minisgl.memory.kv_cache import BaseKVCachePool


class BaseCausalLM(nn.Module, ABC):
    """Common interface for Qwen3 / Llama / etc. models."""

    @abstractmethod
    def forward(
        self,
        batch: Batch,
        kv_pool: BaseKVCachePool,
        attn_backend: AttentionBackend,
    ) -> torch.Tensor:
        """Run transformer forward pass and return logits for the last token of each request."""

    @abstractmethod
    def load_weights(self, model_path: str) -> None:
        """Load safetensors weights from a local HuggingFace model directory."""
