"""Top-level MiniSGLEngine facade wiring Tokenizer, ModelRunner, KVPool, StaticPageTable, RadixCache, & Scheduler."""

from __future__ import annotations

import uuid
from typing import Optional

import torch
from transformers import AutoTokenizer

from minisgl.config import EngineConfig, KVCacheDtype, SamplingParams
from minisgl.core.request import GenerationOutput, Request
from minisgl.distributed.parallel_state import ParallelState
from minisgl.engine.model_runner import ModelRunner
from minisgl.memory.kv_cache import BaseKVCachePool, PagedKVCachePool, QuantizedKVCachePool
from minisgl.memory.page_table import StaticPageTable
from minisgl.memory.radix_cache import RadixCache
from minisgl.models.qwen3 import Qwen3ForCausalLM
from minisgl.scheduler.scheduler import Scheduler

_DTYPE_MAP = {
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "float16": torch.float16,
    "fp16": torch.float16,
    "float32": torch.float32,
    "fp32": torch.float32,
}


class MiniSGLEngine:
    """User-facing inference engine orchestrating Tokenizer, Scheduler, and ModelRunner."""

    def __init__(
        self,
        config: EngineConfig,
        scheduler: Optional[Scheduler] = None,
        model_runner: Optional[ModelRunner] = None,
        tokenizer: Optional[object] = None,
    ) -> None:
        self.config = config
        self.scheduler = scheduler
        self.model_runner = model_runner
        self._tokenizer = tokenizer

    @classmethod
    def from_config(cls, config: EngineConfig) -> MiniSGLEngine:
        """Build a fully wired MiniSGLEngine from an EngineConfig."""
        ParallelState.initialize(config.parallel)
        dtype = _DTYPE_MAP[config.dtype]

        try:
            tokenizer = AutoTokenizer.from_pretrained(config.model_path, local_files_only=True)
        except Exception:
            tokenizer = AutoTokenizer.from_pretrained(config.model_path)

        model = Qwen3ForCausalLM.from_pretrained(
            config.model_path, dtype=dtype, device=config.device
        )
        hf_cfg = model.hf_config
        head_dim = getattr(hf_cfg, "head_dim", hf_cfg.hidden_size // hf_cfg.num_attention_heads)
        num_kv_heads = hf_cfg.num_key_value_heads // config.parallel.tp_size

        kv_pool: BaseKVCachePool
        if config.kv_cache_dtype == KVCacheDtype.INT8:
            kv_pool = QuantizedKVCachePool(
                num_layers=hf_cfg.num_hidden_layers,
                max_total_tokens=config.max_total_tokens,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
                device=config.device,
                allocate_on_init=True,
            )
        else:
            kv_pool = PagedKVCachePool(
                num_layers=hf_cfg.num_hidden_layers,
                max_total_tokens=config.max_total_tokens,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
                dtype=dtype,
                device=config.device,
                allocate_on_init=True,
            )

        page_table = StaticPageTable(
            max_num_reqs=config.max_num_reqs,
            max_seq_len=config.max_seq_len,
            device=config.device,
        )
        prefix_cache = RadixCache(kv_pool=kv_pool) if config.enable_radix_cache else None
        scheduler = Scheduler(
            config=config,
            kv_pool=kv_pool,
            prefix_cache=prefix_cache,
            page_table=page_table,
        )
        model_runner = ModelRunner(config=config, model=model, kv_pool=kv_pool)

        if config.enable_cuda_graph:
            model_runner.capture_cuda_graphs(
                page_table=page_table,
                vocab_size=hf_cfg.vocab_size,
                dtype=dtype,
            )

        return cls(
            config=config,
            scheduler=scheduler,
            model_runner=model_runner,
            tokenizer=tokenizer,
        )

    def generate(
        self,
        prompts: list[str],
        sampling_params: Optional[SamplingParams | list[SamplingParams]] = None,
    ) -> list[GenerationOutput]:
        """Offline batch generation API preserving input prompt order."""
        if self.scheduler is None or self.model_runner is None or self._tokenizer is None:
            raise RuntimeError(
                "MiniSGLEngine is not initialized. Use MiniSGLEngine.from_config(config)."
            )

        if sampling_params is None:
            params_list = [SamplingParams() for _ in prompts]
        elif isinstance(sampling_params, SamplingParams):
            params_list = [sampling_params for _ in prompts]
        else:
            if len(sampling_params) != len(prompts):
                raise ValueError("sampling_params list length must match prompts length")
            params_list = sampling_params

        req_order: list[str] = []
        for prompt, params in zip(prompts, params_list):
            req_id = uuid.uuid4().hex[:8]
            req_order.append(req_id)
            input_ids = self._tokenizer.encode(prompt)
            req = Request(
                req_id=req_id,
                prompt=prompt,
                input_ids=input_ids,
                sampling_params=params,
            )
            self.scheduler.add_request(req)

        finished_by_id: dict[str, Request] = {}
        eos_id = getattr(self._tokenizer, "eos_token_id", None)

        while self.scheduler.has_unfinished_requests():
            batch = self.scheduler.get_next_batch()
            if batch is None:
                break
            next_tokens = self.model_runner.forward(batch)
            for done_req in self.scheduler.update_after_step(batch, next_tokens, eos_id):
                finished_by_id[done_req.req_id] = done_req

        return [
            GenerationOutput(
                req_id=finished_by_id[rid].req_id,
                prompt=finished_by_id[rid].prompt,
                output_text=self._tokenizer.decode(
                    finished_by_id[rid].output_ids, skip_special_tokens=True
                ),
                output_ids=finished_by_id[rid].output_ids,
                finish_reason=finished_by_id[rid].status.value,
                prompt_tokens=finished_by_id[rid].prompt_len,
                completion_tokens=len(finished_by_id[rid].output_ids),
                cached_prefix_tokens=finished_by_id[rid].prefix_len,
            )
            for rid in req_order
        ]
