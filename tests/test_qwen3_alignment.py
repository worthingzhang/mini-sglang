"""Single-request Prefill & Decode alignment tests against HuggingFace Qwen3-0.6B."""

from __future__ import annotations

import pytest
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from minisgl.attention.base import TorchSDPABackend
from minisgl.config import SamplingParams
from minisgl.core.batch import Batch, ForwardMode
from minisgl.core.request import Request
from minisgl.memory.kv_cache import PagedKVCachePool
from minisgl.models.qwen3 import Qwen3ForCausalLM

MODEL_PATH = "Qwen/Qwen3-0.6B"
DEVICE = "cuda:0"
DTYPE = torch.bfloat16


@pytest.fixture(scope="module")
def models_and_tokenizer():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required for Qwen3-0.6B alignment tests")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, local_files_only=True)
    hf_model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH, dtype=DTYPE, local_files_only=True
    ).to(DEVICE)
    hf_model.eval()

    mini_model = Qwen3ForCausalLM.from_pretrained(
        MODEL_PATH, dtype=DTYPE, device=DEVICE
    )
    return hf_model, mini_model, tokenizer


@torch.inference_mode()
def run_mini_single_request(
    model: Qwen3ForCausalLM,
    input_ids: list[int],
    max_new_tokens: int,
) -> tuple[list[int], torch.Tensor]:
    """Run single-request Prefill + Decode using Mini-SGLang components."""
    cfg = model.hf_config
    head_dim = getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)
    kv_pool = PagedKVCachePool(
        num_layers=cfg.num_hidden_layers,
        max_total_tokens=len(input_ids) + max_new_tokens + 8,
        num_kv_heads=cfg.num_key_value_heads,
        head_dim=head_dim,
        dtype=DTYPE,
        device=DEVICE,
        allocate_on_init=True,
    )
    backend = TorchSDPABackend()
    req = Request(
        req_id="align-0",
        prompt="",
        input_ids=list(input_ids),
        sampling_params=SamplingParams(max_new_tokens=max_new_tokens, temperature=0.0),
    )

    # --- Prefill step ---
    prompt_len = len(input_ids)
    prefill_slots = kv_pool.alloc(prompt_len)
    req_to_token = torch.empty((1, prompt_len + max_new_tokens), dtype=torch.long, device=DEVICE)
    req_to_token[0, :prompt_len] = prefill_slots

    prefill_batch = Batch(
        reqs=[req],
        forward_mode=ForwardMode.PREFILL,
        input_ids=torch.tensor(input_ids, dtype=torch.long, device=DEVICE),
        positions=torch.arange(prompt_len, dtype=torch.long, device=DEVICE),
        seq_lens=torch.tensor([prompt_len], dtype=torch.long, device=DEVICE),
        prefix_lens=torch.tensor([0], dtype=torch.long, device=DEVICE),
        out_cache_loc=prefill_slots,
        req_to_token=req_to_token,
    )
    prefill_logits = model.forward(prefill_batch, kv_pool, backend)  # [1, vocab_size]
    next_token = int(prefill_logits.argmax(dim=-1).item())
    generated = [next_token]

    # --- Decode steps ---
    cur_len = prompt_len
    for _ in range(max_new_tokens - 1):
        decode_slot = kv_pool.alloc(1)
        req_to_token[0, cur_len] = decode_slot[0]
        cur_len += 1

        decode_batch = Batch(
            reqs=[req],
            forward_mode=ForwardMode.DECODE,
            input_ids=torch.tensor([next_token], dtype=torch.long, device=DEVICE),
            positions=torch.tensor([cur_len - 1], dtype=torch.long, device=DEVICE),
            seq_lens=torch.tensor([cur_len], dtype=torch.long, device=DEVICE),
            prefix_lens=torch.tensor([cur_len - 1], dtype=torch.long, device=DEVICE),
            out_cache_loc=decode_slot,
            req_to_token=req_to_token,
        )
        decode_logits = model.forward(decode_batch, kv_pool, backend)
        next_token = int(decode_logits.argmax(dim=-1).item())
        generated.append(next_token)

    return generated, prefill_logits


@pytest.mark.parametrize(
    "prompt",
    [
        "The key idea behind KV cache in LLM inference is",
        "1 + 2 + 3 + 4 + 5 =",
    ],
)
@torch.inference_mode()
def test_qwen3_greedy_matches_hf(models_and_tokenizer, prompt: str) -> None:
    hf_model, mini_model, tokenizer = models_and_tokenizer
    max_new_tokens = 32

    input_ids = tokenizer.encode(prompt)
    hf_inputs = torch.tensor([input_ids], dtype=torch.long, device=DEVICE)

    # 1. Check Prefill logits precision against HuggingFace
    hf_prefill_logits = hf_model(hf_inputs).logits[:, -1, :]
    mini_tokens, mini_prefill_logits = run_mini_single_request(
        mini_model, input_ids, max_new_tokens=max_new_tokens
    )
    max_diff = (hf_prefill_logits - mini_prefill_logits).abs().max().item()
    assert max_diff < 1e-1, f"Prefill logits diverged: max_diff={max_diff}"

    # 2. Check 100% token-by-token greedy decoding match
    hf_out = hf_model.generate(
        hf_inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        eos_token_id=None,  # Force exact max_new_tokens so both produce same length
    )
    hf_tokens = hf_out[0, len(input_ids) :].tolist()

    assert mini_tokens == hf_tokens, (
        f"Greedy tokens mismatch!\n"
        f"HF  : {hf_tokens}\n"
        f"Mini: {mini_tokens}\n"
        f"HF text  : {tokenizer.decode(hf_tokens)!r}\n"
        f"Mini text: {tokenizer.decode(mini_tokens)!r}"
    )
