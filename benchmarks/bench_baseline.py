"""Benchmark scaffold for comparing HuggingFace baseline vs Mini-SGLang.

Metrics to track across all stages:
- TTFT (Time To First Token)
- TPOT (Time Per Output Token)
- Throughput (tokens/sec)
- Peak GPU memory (MB)
"""

from __future__ import annotations

import argparse
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def run_hf_baseline(model_path: str, prompts: list[str], max_new_tokens: int) -> None:
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
    ).to(device)
    model.eval()

    # Warmup
    inputs = tokenizer(prompts[0], return_tensors="pt").to(device)
    with torch.inference_mode():
        _ = model.generate(**inputs, max_new_tokens=8, do_sample=False)
    torch.cuda.synchronize()

    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    total_gen_tokens = 0
    with torch.inference_mode():
        for p in prompts:
            inp = tokenizer(p, return_tensors="pt").to(device)
            out = model.generate(**inp, max_new_tokens=max_new_tokens, do_sample=False)
            total_gen_tokens += out.shape[1] - inp["input_ids"].shape[1]
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    peak_mb = torch.cuda.max_memory_allocated() / (1024**2)

    print(f"[HF Baseline] model={model_path}")
    print(f"  Prompts: {len(prompts)}, Generated tokens: {total_gen_tokens}")
    print(f"  Total time: {elapsed:.3f}s, Throughput: {total_gen_tokens / elapsed:.1f} tok/s")
    print(f"  Peak GPU Mem: {peak_mb:.1f} MB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    args = parser.parse_args()

    sample_prompts = [
        "Explain what KV Cache is in LLM inference in one paragraph.",
        "What is the difference between Prefill and Decode phases?",
        "Why does Continuous Batching improve GPU utilization?",
        "How does RadixAttention reuse KV Cache across requests?",
    ]
    run_hf_baseline(args.model, sample_prompts, args.max_new_tokens)
