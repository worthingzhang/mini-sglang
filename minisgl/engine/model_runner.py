"""ModelRunner executes forward passes on GPU and manages KV pool, AttentionBackend, & CUDA Graph."""

from __future__ import annotations

from typing import Optional

import torch

from minisgl.attention.base import AttentionBackend, create_attention_backend
from minisgl.config import AttentionBackendType, EngineConfig
from minisgl.core.batch import Batch
from minisgl.engine.cuda_graph_runner import CudaGraphRunner
from minisgl.layers.sampler import Sampler
from minisgl.memory.kv_cache import BaseKVCachePool
from minisgl.memory.page_table import StaticPageTable
from minisgl.models.base import BaseCausalLM


class ModelRunner:
    """Owns the model, KV cache pool, attention backend, sampler, and optional CUDA Graph runner."""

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
        self.cuda_graph_runner: Optional[CudaGraphRunner] = None

    def capture_cuda_graphs(
        self,
        page_table: StaticPageTable,
        vocab_size: int,
        dtype: torch.dtype,
    ) -> None:
        """Capture bucketed CUDA Graphs for Decode phase."""
        if self.model is None or self.kv_pool is None:
            raise RuntimeError("ModelRunner requires model and kv_pool before capturing CUDA Graphs")
        if self.config.attention_backend == AttentionBackendType.TORCH_SDPA:
            raise ValueError(
                "CUDA Graph capture is incompatible with TORCH_SDPA (uses .item() sync). "
                "Use AttentionBackendType.TRITON instead."
            )
        if self.device.type != "cuda":
            return

        valid_bs = [bs for bs in self.config.cuda_graph_bs if bs <= self.config.max_num_reqs]
        if not valid_bs:
            valid_bs = [self.config.max_num_reqs]

        self.cuda_graph_runner = CudaGraphRunner(
            model=self.model,
            kv_pool=self.kv_pool,
            attn_backend=self.attn_backend,
            page_table=page_table,
            capture_bs=valid_bs,
            vocab_size=vocab_size,
            dtype=dtype,
            device=self.device,
        )
        self.cuda_graph_runner.capture()

    @torch.inference_mode()
    def forward(self, batch: Batch) -> list[int]:
        """Run one forward step (Prefill eager, Decode via CUDA Graph if enabled) and sample."""
        if self.model is None or self.kv_pool is None:
            raise RuntimeError("ModelRunner requires both model and kv_pool to be initialized.")

        if (
            batch.is_decode
            and self.cuda_graph_runner is not None
            and self.cuda_graph_runner.can_run(batch.batch_size)
        ):
            logits = self.cuda_graph_runner.replay(batch)
        else:
            self.attn_backend.init_forward_metadata(batch)
            logits = self.model.forward(batch, self.kv_pool, self.attn_backend)

        sampling_params = [req.sampling_params for req in batch.reqs]
        return self.sampler(logits, sampling_params)
