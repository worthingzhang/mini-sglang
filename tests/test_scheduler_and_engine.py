"""Unit tests for Continuous Batching Scheduler + E2E Qwen3-0.6B Engine alignment."""

from __future__ import annotations

import pytest
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from minisgl.config import EngineConfig, SamplingParams
from minisgl.core.batch import ForwardMode
from minisgl.core.request import Request, RequestStatus
from minisgl.engine.engine import MiniSGLEngine
from minisgl.memory.kv_cache import PagedKVCachePool
from minisgl.memory.radix_cache import RadixCache
from minisgl.scheduler.scheduler import Scheduler

MODEL_PATH = "Qwen/Qwen3-0.6B"
DEVICE = "cuda:0"


def _make_cpu_scheduler(
    max_total_tokens: int = 32,
    max_num_reqs: int = 2,
    enable_radix: bool = False,
) -> tuple[Scheduler, PagedKVCachePool, RadixCache | None]:
    cfg = EngineConfig(
        model_path="dummy",
        device="cpu",
        max_num_reqs=max_num_reqs,
        max_total_tokens=max_total_tokens,
        enable_radix_cache=enable_radix,
    )
    pool = PagedKVCachePool(
        num_layers=1,
        max_total_tokens=max_total_tokens,
        num_kv_heads=2,
        head_dim=4,
        dtype=torch.float32,
        device="cpu",
        allocate_on_init=False,
    )
    radix = RadixCache(kv_pool=pool) if enable_radix else None
    sched = Scheduler(config=cfg, kv_pool=pool, prefix_cache=radix)
    return sched, pool, radix


def test_scheduler_continuous_batching_and_dynamic_admission() -> None:
    sched, pool, _ = _make_cpu_scheduler(max_total_tokens=32, max_num_reqs=2, enable_radix=False)

    # 3 requests, max_num_reqs=2: r1 finishes after 1 token, allowing r3 to enter immediately
    r1 = Request("r1", "", [1, 2, 3], SamplingParams(max_new_tokens=1, ignore_eos=True))
    r2 = Request("r2", "", [4, 5], SamplingParams(max_new_tokens=3, ignore_eos=True))
    r3 = Request("r3", "", [6, 7, 8, 9], SamplingParams(max_new_tokens=2, ignore_eos=True))
    for r in (r1, r2, r3):
        sched.add_request(r)

    # Step 1: Prefill r1 and r2 (max_num_reqs=2)
    b1 = sched.get_next_batch()
    assert b1 is not None and b1.forward_mode == ForwardMode.PREFILL
    assert [r.req_id for r in b1.reqs] == ["r1", "r2"]
    done1 = sched.update_after_step(b1, [101, 201])
    assert [r.req_id for r in done1] == ["r1"]
    assert r1.status == RequestStatus.FINISHED_LENGTH

    # Step 2: Prefill-first immediately admits r3 while r2 is still running
    b2 = sched.get_next_batch()
    assert b2 is not None and b2.forward_mode == ForwardMode.PREFILL
    assert [r.req_id for r in b2.reqs] == ["r3"]
    sched.update_after_step(b2, [301])

    # Step 3: Decode both r2 and r3 together
    b3 = sched.get_next_batch()
    assert b3 is not None and b3.forward_mode == ForwardMode.DECODE
    assert [r.req_id for r in b3.reqs] == ["r2", "r3"]
    done3 = sched.update_after_step(b3, [202, 302])
    assert [r.req_id for r in done3] == ["r3"]

    # Step 4: Final decode for r2
    b4 = sched.get_next_batch()
    assert b4 is not None and b4.forward_mode == ForwardMode.DECODE
    assert [r.req_id for r in b4.reqs] == ["r2"]
    done4 = sched.update_after_step(b4, [203])
    assert [r.req_id for r in done4] == ["r2"]

    assert not sched.has_unfinished_requests()
    assert pool.available_size() == 32  # Zero KV slot leak


def test_scheduler_preemption_under_tight_kv_budget() -> None:
    # Tight capacity: 8 slots total. r1 (len 4) + r2 (len 4) fill all 8 slots at Prefill.
    # On Decode, we need 2 more slots -> r2 must be preempted so r1 can finish, then r2 resumes!
    sched, pool, _ = _make_cpu_scheduler(max_total_tokens=8, max_num_reqs=2, enable_radix=False)

    r1 = Request("r1", "", [1, 2, 3, 4], SamplingParams(max_new_tokens=3, ignore_eos=True))
    r2 = Request("r2", "", [5, 6, 7, 8], SamplingParams(max_new_tokens=2, ignore_eos=True))
    sched.add_request(r1)
    sched.add_request(r2)

    finished_ids: list[str] = []
    steps = 0
    while sched.has_unfinished_requests():
        batch = sched.get_next_batch()
        assert batch is not None
        next_toks = [90 + steps for _ in batch.reqs]
        done = sched.update_after_step(batch, next_toks)
        finished_ids.extend(r.req_id for r in done)
        steps += 1
        assert steps < 20

    assert set(finished_ids) == {"r1", "r2"}
    assert len(r1.output_ids) == 3
    assert len(r2.output_ids) == 2
    assert pool.available_size() == 8  # Zero KV slot leak after preemption


def test_scheduler_full_prompt_cache_hit_keeps_one_uncached_token() -> None:
    sched, pool, radix = _make_cpu_scheduler(max_total_tokens=32, max_num_reqs=2, enable_radix=True)
    assert radix is not None

    prompt = [10, 20, 30, 40]
    r1 = Request("r1", "", list(prompt), SamplingParams(max_new_tokens=2, ignore_eos=True))
    sched.add_request(r1)
    while sched.has_unfinished_requests():
        b = sched.get_next_batch()
        assert b is not None
        sched.update_after_step(b, [50 for _ in b.reqs])

    # Now send exact same prompt again -> must reuse 3 tokens and still forward 1 token
    r2 = Request("r2", "", list(prompt), SamplingParams(max_new_tokens=1, ignore_eos=True))
    sched.add_request(r2)
    b_prefill = sched.get_next_batch()
    assert b_prefill is not None and b_prefill.forward_mode == ForwardMode.PREFILL
    assert r2.prefix_len == 3
    assert b_prefill.input_ids is not None and b_prefill.input_ids.tolist() == [40]
    sched.update_after_step(b_prefill, [51])

    # Evict everything and verify zero KV slot leak
    radix.evict(100)
    assert pool.available_size() == 32


@torch.inference_mode()
def test_e2e_engine_continuous_batching_and_radix_cache_matches_hf() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for E2E Qwen3-0.6B engine test")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, local_files_only=True)
    hf_model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH, dtype=torch.bfloat16, local_files_only=True
    ).to(DEVICE)
    hf_model.eval()

    engine = MiniSGLEngine.from_config(
        EngineConfig(
            model_path=MODEL_PATH,
            dtype="bfloat16",
            device=DEVICE,
            max_num_reqs=4,
            max_total_tokens=1024,
            enable_radix_cache=True,
        )
    )

    shared_prefix = (
        "You are an expert LLM inference engineer. Answer concisely and accurately.\n"
        "Question: "
    )
    prompts_round1 = [
        shared_prefix + "What is PagedAttention?",
        "Compute: 12 * 12 =",
    ]
    params_round1 = [
        SamplingParams(max_new_tokens=20, temperature=0.0, ignore_eos=True),
        SamplingParams(max_new_tokens=12, temperature=0.0, ignore_eos=True),
    ]

    # Round 1: Multi-request Continuous Batching with different lengths & max_new_tokens
    outputs_r1 = engine.generate(prompts_round1, params_round1)
    for prompt, params, out in zip(prompts_round1, params_round1, outputs_r1):
        ids = tokenizer.encode(prompt)
        hf_out = hf_model.generate(
            torch.tensor([ids], device=DEVICE),
            max_new_tokens=params.max_new_tokens,
            do_sample=False,
            eos_token_id=None,
        )
        hf_tokens = hf_out[0, len(ids) :].tolist()
        assert out.output_ids == hf_tokens

    # Round 2: Two new prompts sharing `shared_prefix` -> must hit RadixCache & match HF 100%
    prompts_round2 = [
        shared_prefix + "What is RadixAttention?",
        shared_prefix + "What is PagedAttention?",  # 100% prompt hit!
    ]
    params_round2 = SamplingParams(max_new_tokens=16, temperature=0.0, ignore_eos=True)
    outputs_r2 = engine.generate(prompts_round2, params_round2)

    assert outputs_r2[0].cached_prefix_tokens >= len(tokenizer.encode(shared_prefix)) - 1
    assert outputs_r2[1].cached_prefix_tokens == outputs_r2[1].prompt_tokens - 1

    for prompt, out in zip(prompts_round2, outputs_r2):
        ids = tokenizer.encode(prompt)
        hf_out = hf_model.generate(
            torch.tensor([ids], device=DEVICE),
            max_new_tokens=16,
            do_sample=False,
            eos_token_id=None,
        )
        hf_tokens = hf_out[0, len(ids) :].tolist()
        assert out.output_ids == hf_tokens

    # Evict entire RadixCache and verify 0 leaked GPU KV slots
    assert engine.scheduler is not None and engine.scheduler.prefix_cache is not None
    engine.scheduler.prefix_cache.evict(10_000)
    assert engine.scheduler.kv_pool.available_size() == 1024
