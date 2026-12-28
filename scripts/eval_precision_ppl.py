"""Phase 6: Standard Dataset Perplexity (PPL) & Multi-Length Quantization Error Evaluation.

Separates:
  1. Attention implementation numeric delta: BF16 Triton vs BF16 PyTorch SDPA
  2. INT8 KV quantization delta: INT8 Triton vs BF16 Triton
Uses locally cached HuggingFaceFW/fineweb-edu (or custom text file) on Qwen3-8B.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from minisgl.attention.base import TorchSDPABackend
from minisgl.attention.triton_backend import TritonAttentionBackend
from minisgl.config import SamplingParams
from minisgl.core.batch import Batch, ForwardMode
from minisgl.core.request import Request
from minisgl.memory.kv_cache import PagedKVCachePool, QuantizedKVCachePool
from minisgl.memory.page_table import StaticPageTable
from minisgl.models.qwen3 import Qwen3ForCausalLM


def load_eval_texts(num_samples: int = 8) -> list[str]:
    """Load WikiText-2-raw-v1 test split (standard LLM PPL benchmark) as long passages."""
    from datasets import load_dataset

    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    full_text = "\n".join(line for line in ds["text"] if line and line.strip())
    # Split into non-overlapping ~4000-char (~800+ token) chunks
    chunk_size = 4000
    chunks = [
        full_text[i : i + chunk_size]
        for i in range(0, len(full_text) - chunk_size, chunk_size)
    ]
    return chunks[:num_samples]


@torch.inference_mode()
def eval_autoregressive_ppl(
    model: Qwen3ForCausalLM,
    token_ids: list[int],
    prefix_len: int,
    eval_len: int,
    mode: str,
    device: str,
) -> tuple[float, list[torch.Tensor]]:
    """Prefill `prefix_len` tokens then step-by-step teacher-forced Decode over `eval_len` tokens.

    Returns (perplexity, list of per-step logits) so we directly measure INT8 KV Cache impact
    during Decode!
    """
    cfg = model.hf_config
    head_dim = getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)
    total_len = prefix_len + eval_len

    if mode == "int8_triton":
        pool = QuantizedKVCachePool(cfg.num_hidden_layers, total_len + 16, cfg.num_key_value_heads, head_dim, device, allocate_on_init=True)
        backend = TritonAttentionBackend()
    elif mode == "bf16_triton":
        pool = PagedKVCachePool(cfg.num_hidden_layers, total_len + 16, cfg.num_key_value_heads, head_dim, torch.bfloat16, device, allocate_on_init=True)
        backend = TritonAttentionBackend()
    else:
        pool = PagedKVCachePool(cfg.num_hidden_layers, total_len + 16, cfg.num_key_value_heads, head_dim, torch.bfloat16, device, allocate_on_init=True)
        backend = TorchSDPABackend()

    pt = StaticPageTable(2, total_len + 16, device)
    r_idx = pt.alloc_req_slot()
    req = Request("ppl-0", "", token_ids[:prefix_len], SamplingParams(max_new_tokens=eval_len))

    # Prefill prefix
    pre_slots = pool.alloc(prefix_len)
    pt.write_prefill(r_idx, 0, pre_slots)
    pre_batch = Batch(
        reqs=[req],
        forward_mode=ForwardMode.PREFILL,
        input_ids=torch.tensor(token_ids[:prefix_len], dtype=torch.long, device=device),
        positions=torch.arange(prefix_len, dtype=torch.long, device=device),
        seq_lens=torch.tensor([prefix_len], dtype=torch.int32, device=device),
        prefix_lens=torch.tensor([0], dtype=torch.int32, device=device),
        out_cache_loc=pre_slots,
        req_pool_indices=torch.tensor([r_idx], dtype=torch.int32, device=device),
        page_table=pt.table,
    )
    backend.init_forward_metadata(pre_batch)
    logits = model.forward(pre_batch, pool, backend)  # predicts token_ids[prefix_len]

    nll_sum = 0.0
    logits_list = [logits[0].float().cpu()]
    nll_sum += F.cross_entropy(logits.float(), torch.tensor([token_ids[prefix_len]], device=device)).item()

    for step in range(1, eval_len):
        cur_pos = prefix_len + step - 1
        slot = pool.alloc(1)
        req_t = torch.tensor([r_idx], dtype=torch.int32, device=device)
        pos_t = torch.tensor([cur_pos], dtype=torch.long, device=device)
        pt.write_decode_batch(req_t, pos_t, slot)
        dec_batch = Batch(
            reqs=[req],
            forward_mode=ForwardMode.DECODE,
            input_ids=torch.tensor([token_ids[cur_pos]], dtype=torch.long, device=device),
            positions=pos_t,
            seq_lens=torch.tensor([cur_pos + 1], dtype=torch.int32, device=device),
            prefix_lens=torch.tensor([cur_pos], dtype=torch.int32, device=device),
            out_cache_loc=slot,
            req_pool_indices=req_t,
            page_table=pt.table,
        )
        logits = model.forward(dec_batch, pool, backend)
        logits_list.append(logits[0].float().cpu())
        nll_sum += F.cross_entropy(logits.float(), torch.tensor([token_ids[cur_pos + 1]], device=device)).item()

    ppl = math.exp(nll_sum / eval_len)
    return ppl, logits_list


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="/data/shared/Qwen3-8B")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--prefix-len", type=int, default=512)
    parser.add_argument("--eval-len", type=int, default=128)
    parser.add_argument("--num-samples", type=int, default=4)
    parser.add_argument("--output", default="reports/precision_ppl_eval.json")
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    texts = load_eval_texts(args.num_samples)
    model = Qwen3ForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device=args.device)

    results = []
    for idx, text in enumerate(texts):
        ids = tokenizer.encode(text)
        if len(ids) < args.prefix_len + args.eval_len + 2:
            continue
        ppl_sdpa, log_sdpa = eval_autoregressive_ppl(model, ids, args.prefix_len, args.eval_len, "bf16_sdpa", args.device)
        ppl_bf16, log_bf16 = eval_autoregressive_ppl(model, ids, args.prefix_len, args.eval_len, "bf16_triton", args.device)
        ppl_int8, log_int8 = eval_autoregressive_ppl(model, ids, args.prefix_len, args.eval_len, "int8_triton", args.device)

        # Separate impl diff (bf16_triton vs bf16_sdpa) from quant diff (int8_triton vs bf16_triton)
        impl_kl = sum(
            F.kl_div(F.log_softmax(b, dim=-1), F.softmax(a, dim=-1), reduction="sum").item()
            for a, b in zip(log_sdpa, log_bf16)
        ) / len(log_sdpa)
        quant_kl = sum(
            F.kl_div(F.log_softmax(c, dim=-1), F.softmax(b, dim=-1), reduction="sum").item()
            for b, c in zip(log_bf16, log_int8)
        ) / len(log_bf16)

        row = {
            "sample_idx": idx,
            "ppl_bf16_sdpa": round(ppl_sdpa, 4),
            "ppl_bf16_triton": round(ppl_bf16, 4),
            "ppl_int8_triton": round(ppl_int8, 4),
            "delta_ppl_impl": round(ppl_bf16 - ppl_sdpa, 4),
            "delta_ppl_quant": round(ppl_int8 - ppl_bf16, 4),
            "mean_kl_impl": round(impl_kl, 6),
            "mean_kl_quant": round(quant_kl, 6),
        }
        results.append(row)
        print(row)

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
