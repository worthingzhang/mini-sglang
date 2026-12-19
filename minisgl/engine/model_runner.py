"""ModelRunner executes forward passes on GPU and manages KV pool & AttentionBackend.

Direction A extension point:
CUDA Graph capture & replay for fixed decode batch sizes lives right here.
"""

from __future__ import annotations

from typing import Optional

import torch

from minisgl.attention.base import AttentionBackend, create_attention_backend
from minisgl.config import EngineConfig
from minisgl.core.batch import Batch
from minisgl.layers.sampler import Sampler
from minisgl.memory.kv_cache import BaseKVCachePool
from minisgl.models.base import BaseCausalLM


class ModelRunner:
    """Owns the model, KV cache pool, attention backend, and sampler."""

    def __init__(
        self,
        config: EngineConfig,
        model: Optional[BaseCausalLM] = None,
        kv_pool: Optional[BaseKVCachePool] = None,
    ) -> None:
        self.config = config
        self.device = torch.device(config.device)
        self.model = model
        self.kv_pool = kv_pool
        self.attn_backend: AttentionBackend = create_attention_backend(config.attention_backend)
        self.sampler = Sampler()

    @torch.inference_mode()
    def forward(self, batch: Batch) -> list[int]:
        """Run one forward step (Prefill or Decode) and sample next tokens."""
        if self.model is None or self.kv_pool is None:
            raise RuntimeError("ModelRunner requires both model and kv_pool to be initialized.")

        self.attn_backend.init_forward_metadata(batch)
        logits = self.model.forward(batch, self.kv_pool, self.attn_backend)
        sampling_params = [req.sampling_params for req in batch.reqs]
        return self.sampler(logits, sampling_params)
