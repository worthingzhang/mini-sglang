"""Top-level MiniSGLEngine facade."""

from __future__ import annotations

import uuid
from typing import Optional

from minisgl.config import EngineConfig, SamplingParams
from minisgl.core.request import GenerationOutput, Request
from minisgl.engine.model_runner import ModelRunner
from minisgl.scheduler.scheduler import Scheduler


class MiniSGLEngine:
    """User-facing inference engine orchestrating Tokenizer, Scheduler, and ModelRunner."""

    def __init__(
        self,
        config: EngineConfig,
        scheduler: Optional[Scheduler] = None,
        model_runner: Optional[ModelRunner] = None,
    ) -> None:
        self.config = config
        self.scheduler = scheduler
        self.model_runner = model_runner
        self._tokenizer = None

    def generate(
        self,
        prompts: list[str],
        sampling_params: Optional[SamplingParams] = None,
    ) -> list[GenerationOutput]:
        """Offline batch generation API."""
        if self.scheduler is None or self.model_runner is None or self._tokenizer is None:
            raise NotImplementedError(
                "Engine components (tokenizer, model, kv_pool, scheduler) will be wired in Stage 1."
            )

        params = sampling_params or SamplingParams()
        for prompt in prompts:
            input_ids = self._tokenizer.encode(prompt)
            req = Request(
                req_id=uuid.uuid4().hex[:8],
                prompt=prompt,
                input_ids=input_ids,
                sampling_params=params,
            )
            self.scheduler.add_request(req)

        finished: list[Request] = []
        eos_id = getattr(self._tokenizer, "eos_token_id", None)

        while self.scheduler.has_unfinished_requests():
            batch = self.scheduler.get_next_batch()
            if batch is None:
                break
            next_tokens = self.model_runner.forward(batch)
            finished.extend(self.scheduler.update_after_step(batch, next_tokens, eos_id))

        return [
            GenerationOutput(
                req_id=req.req_id,
                prompt=req.prompt,
                output_text=self._tokenizer.decode(req.output_ids, skip_special_tokens=True),
                output_ids=req.output_ids,
                finish_reason=req.status.value,
                prompt_tokens=req.prompt_len,
                completion_tokens=len(req.output_ids),
                cached_prefix_tokens=req.prefix_len,
            )
            for req in finished
        ]
