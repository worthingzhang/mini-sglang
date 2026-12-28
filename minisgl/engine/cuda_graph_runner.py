"""Bucketed CUDA Graph Runner for Decode phase.

Captures a `torch.cuda.CUDAGraph` for each configured decode batch size bucket
(e.g., [1, 2, 4, 8, 16, 32]). During replay:
- Live batch tensors are copied in-place (`copy_`) into static GPU input buffers.
- Unused padding entries `[actual_bs : graph_bs]` point to `dummy_row_idx` in the
  static `page_table` and `dummy_slot = 0` in the KV pool with `seq_len = 1`.
- Zero dynamic memory allocation, zero CPU-GPU synchronization.
"""

from __future__ import annotations

import torch

from minisgl.attention.base import AttentionBackend
from minisgl.core.batch import Batch, ForwardMode
from minisgl.memory.kv_cache import BaseKVCachePool
from minisgl.memory.page_table import StaticPageTable
from minisgl.models.base import BaseCausalLM


class CudaGraphRunner:
    """Captures and replays bucketed CUDA Graphs for Decode steps."""

    def __init__(
        self,
        model: BaseCausalLM,
        kv_pool: BaseKVCachePool,
        attn_backend: AttentionBackend,
        page_table: StaticPageTable,
        capture_bs: list[int],
        vocab_size: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        self.model = model
        self.kv_pool = kv_pool
        self.attn_backend = attn_backend
        self.page_table = page_table
        self.capture_bs = sorted(set(bs for bs in capture_bs if bs > 0))
        self.max_bs = max(self.capture_bs)
        self.device = device
        self.dtype = dtype

        # Fixed-address static input & output buffers
        self.input_ids = torch.zeros(self.max_bs, dtype=torch.long, device=device)
        self.positions = torch.zeros(self.max_bs, dtype=torch.long, device=device)
        self.out_cache_loc = torch.zeros(self.max_bs, dtype=torch.int32, device=device)
        self.req_pool_indices = torch.full(
            (self.max_bs,), page_table.dummy_row_idx, dtype=torch.int32, device=device
        )
        self.seq_lens = torch.ones(self.max_bs, dtype=torch.int32, device=device)
        self.output_logits = torch.empty((self.max_bs, vocab_size), dtype=dtype, device=device)

        self.graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self._graph_pool = None

    def can_run(self, batch_size: int) -> bool:
        return batch_size <= self.max_bs and bool(self.graphs)

    def _select_bucket(self, batch_size: int) -> int:
        for bs in self.capture_bs:
            if bs >= batch_size:
                return bs
        raise ValueError(f"batch_size {batch_size} exceeds max captured bs {self.max_bs}")

    @torch.inference_mode()
    def capture(self) -> None:
        """Warmup and capture CUDA Graphs for all configured batch size buckets."""
        # Capture largest bucket first so shared graph memory pool has peak capacity
        for bs in reversed(self.capture_bs):
            self.input_ids[:bs].zero_()
            self.positions[:bs].zero_()
            self.out_cache_loc[:bs].fill_(self.kv_pool.dummy_slot)
            self.req_pool_indices[:bs].fill_(self.page_table.dummy_row_idx)
            self.seq_lens[:bs].fill_(1)

            static_batch = Batch(
                reqs=[],
                forward_mode=ForwardMode.DECODE,
                input_ids=self.input_ids[:bs],
                positions=self.positions[:bs],
                seq_lens=self.seq_lens[:bs],
                out_cache_loc=self.out_cache_loc[:bs],
                req_pool_indices=self.req_pool_indices[:bs],
                page_table=self.page_table.table,
            )

            # Warmup on a side stream (compiles Triton kernels & initializes cuBLAS)
            s = torch.cuda.Stream(device=self.device)
            s.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(s):
                for _ in range(2):
                    logits = self.model.forward(static_batch, self.kv_pool, self.attn_backend)
                    self.output_logits[:bs].copy_(logits)
            torch.cuda.current_stream(self.device).wait_stream(s)
            torch.cuda.synchronize(self.device)

            # Capture graph sharing memory pool across buckets
            g = torch.cuda.CUDAGraph()
            if self._graph_pool is None:
                with torch.cuda.graph(g):
                    logits = self.model.forward(static_batch, self.kv_pool, self.attn_backend)
                    self.output_logits[:bs].copy_(logits)
                self._graph_pool = g.pool()
            else:
                with torch.cuda.graph(g, pool=self._graph_pool):
                    logits = self.model.forward(static_batch, self.kv_pool, self.attn_backend)
                    self.output_logits[:bs].copy_(logits)

            self.graphs[bs] = g

        torch.cuda.synchronize(self.device)

    @torch.inference_mode()
    def replay(self, batch: Batch) -> torch.Tensor:
        """Copy live decode inputs into static buffers, pad with dummy slots, and replay graph."""
        assert batch.input_ids is not None
        assert batch.positions is not None
        assert batch.out_cache_loc is not None
        assert batch.req_pool_indices is not None
        assert batch.seq_lens is not None

        actual_bs = batch.input_ids.shape[0]
        graph_bs = self._select_bucket(actual_bs)

        # In-place copy live tensors
        self.input_ids[:actual_bs].copy_(batch.input_ids)
        self.positions[:actual_bs].copy_(batch.positions)
        self.out_cache_loc[:actual_bs].copy_(batch.out_cache_loc)
        self.req_pool_indices[:actual_bs].copy_(batch.req_pool_indices)
        self.seq_lens[:actual_bs].copy_(batch.seq_lens)

        # Fill padding slice with dummy row & dummy slot (safe finite no-op)
        if actual_bs < graph_bs:
            self.input_ids[actual_bs:graph_bs].zero_()
            self.positions[actual_bs:graph_bs].zero_()
            self.out_cache_loc[actual_bs:graph_bs].fill_(self.kv_pool.dummy_slot)
            self.req_pool_indices[actual_bs:graph_bs].fill_(self.page_table.dummy_row_idx)
            self.seq_lens[actual_bs:graph_bs].fill_(1)

        self.graphs[graph_bs].replay()
        return self.output_logits[:actual_bs]
