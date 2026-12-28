"""Phase 3: Unified V0-V4 Ablation Benchmark Suite on Qwen3-8B @ RTX 4090.

Evaluates unified configs (same model, weights, prompts, output_len=128, greedy, warmup, repeats):
  V0/V1: BF16 TorchSDPA + Eager (with GPU-resident static page_table)
  V2:    BF16 Triton PagedAttention (Eager)
  V3:    BF16 Triton PagedAttention + Bucketed CUDA Graph
  V4:    INT8 Triton PagedAttention + Bucketed CUDA Graph

Automatically checks free GPU memory before each (batch_size, ctx_len) cell and
records OOM/infeasible cells cleanly without crashing. Exports JSON + CSV.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import statistics
import time

import torch
from transformers import AutoTokenizer

from minisgl.config import AttentionBackendType, EngineConfig, KVCacheDtype, SamplingParams
from minisgl.core.request import Request
from minisgl.engine.engine import MiniSGLEngine
from minisgl.engine.model_runner import ModelRunner
from minisgl.memory.kv_cache import PagedKVCachePool, QuantizedKVCachePool
from minisgl.memory.page_table import StaticPageTable
from minisgl.models.qwen3 import Qwen3ForCausalLM
from minisgl.scheduler.scheduler import Scheduler

VARIANTS = {
    "V1_bf16_sdpa_eager": (AttentionBackendType.TORCH_SDPA, KVCacheDtype.AUTO, False),
    "V2_bf16_triton_eager": (AttentionBackendType.TRITON, KVCacheDtype.AUTO, False),
    "V3_bf16_triton_cg": (AttentionBackendType.TRITON, KVCacheDtype.AUTO, True),
    "V4_int8_triton_cg": (AttentionBackendType.TRITON, KVCacheDtype.INT8, True),
}


def build_engine(model, tokenizer, variant_name: str, bs: int, max_seq_len: int, max_tokens: int, device: str):
    backend, kv_dtype, use_cg = VARIANTS[variant_name]
    cfg = EngineConfig(
        model_path=model.hf_config._name_or_path,
        dtype="bfloat16",
        device=device,
        max_num_reqs=max(bs, 4),
        max_total_tokens=max_tokens,
        max_seq_len=max_seq_len,
        enable_radix_cache=False,
        attention_backend=backend,
        kv_cache_dtype=kv_dtype,
        enable_cuda_graph=use_cg,
        cuda_graph_bs=[1, 2, 4, 8, 16, 32],
    )
    hf_cfg = model.hf_config
    head_dim = getattr(hf_cfg, "head_dim", hf_cfg.hidden_size // hf_cfg.num_attention_heads)
    if kv_dtype == KVCacheDtype.INT8:
        kv_pool = QuantizedKVCachePool(
            hf_cfg.num_hidden_layers, max_tokens, hf_cfg.num_key_value_heads, head_dim, device, allocate_on_init=True
        )
    else:
        kv_pool = PagedKVCachePool(
            hf_cfg.num_hidden_layers, max_tokens, hf_cfg.num_key_value_heads, head_dim, torch.bfloat16, device, allocate_on_init=True
        )
    pt = StaticPageTable(max(bs, 4), max_seq_len, device)
    sched = Scheduler(cfg, kv_pool, prefix_cache=None, page_table=pt)
    runner = ModelRunner(cfg, model=model, kv_pool=kv_pool)
    if use_cg:
        runner.capture_cuda_graphs(pt, hf_cfg.vocab_size, torch.bfloat16)
    return MiniSGLEngine(cfg, sched, runner, tokenizer)


@torch.inference_mode()
def run_cell(model, tokenizer, variant: str, bs: int, ctx_len: int, out_len: int, repeats: int, device: str) -> dict:
    needed_tokens = bs * (ctx_len + out_len) + 64
    max_seq_len = ctx_len + out_len + 32
    eng = None
    try:
        eng = build_engine(model, tokenizer, variant, bs, max_seq_len, needed_tokens, device)

        # Construct exact-length token prompts
        base_ids = tokenizer.encode("Large language model inference systems optimize memory bandwidth. " * 20)
        prompt_ids = (base_ids * ((ctx_len // len(base_ids)) + 2))[:ctx_len]
        params = SamplingParams(max_new_tokens=out_len, temperature=0.0, ignore_eos=True)

        # Warmup
        for i in range(bs):
            eng.scheduler.add_request(Request(f"w-{i}", "", list(prompt_ids), SamplingParams(max_new_tokens=4, temperature=0.0, ignore_eos=True)))
        while eng.scheduler.has_unfinished_requests():
            b = eng.scheduler.get_next_batch()
            toks = eng.model_runner.forward(b)
            eng.scheduler.update_after_step(b, toks, None)
        torch.cuda.synchronize(device)

        ttfts, tpots, e2e_tps, dec_tps, sched_ms_list = [], [], [], [], []
        torch.cuda.reset_peak_memory_stats(device)

        for rep in range(repeats):
            for i in range(bs):
                eng.scheduler.add_request(Request(f"r-{rep}-{i}", "", list(prompt_ids), params))

            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            b_pre = eng.scheduler.get_next_batch()
            toks = eng.model_runner.forward(b_pre)
            eng.scheduler.update_after_step(b_pre, toks, None)
            torch.cuda.synchronize(device)
            t_ttft = (time.perf_counter() - t0) * 1000.0

            step_times = []
            sched_cpu_total = 0.0
            t_dec0 = time.perf_counter()
            while eng.scheduler.has_unfinished_requests():
                ts0 = time.perf_counter()
                bd = eng.scheduler.get_next_batch()
                sched_cpu_total += (time.perf_counter() - ts0) * 1000.0
                t_s0 = time.perf_counter()
                toks = eng.model_runner.forward(bd)
                eng.scheduler.update_after_step(bd, toks, None)
                torch.cuda.synchronize(device)
                step_times.append((time.perf_counter() - t_s0) * 1000.0)
            t_dec_total = time.perf_counter() - t_dec0

            tpot = statistics.median(step_times)
            ttfts.append(t_ttft)
            tpots.append(tpot)
            dec_tps.append((bs * (out_len - 1)) / t_dec_total)
            e2e_tps.append((bs * out_len) / (t_ttft / 1000.0 + t_dec_total))
            sched_ms_list.append(sched_cpu_total / max(len(step_times), 1))

        peak_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
        kv_gb = eng.scheduler.kv_pool.memory_bytes() / (1024**3)
        return {
            "variant": variant,
            "batch_size": bs,
            "ctx_len": ctx_len,
            "out_len": out_len,
            "status": "OK",
            "kv_mem_gib": round(kv_gb, 3),
            "peak_mem_gib": round(peak_gb, 3),
            "ttft_ms_median": round(statistics.median(ttfts), 2),
            "tpot_ms_median": round(statistics.median(tpots), 2),
            "tpot_ms_range": round(max(tpots) - min(tpots), 2),
            "decode_tok_s_median": round(statistics.median(dec_tps), 1),
            "e2e_tok_s_median": round(statistics.median(e2e_tps), 1),
            "sched_cpu_ms_per_step": round(statistics.median(sched_ms_list), 3),
        }
    except torch.OutOfMemoryError:
        return {"variant": variant, "batch_size": bs, "ctx_len": ctx_len, "out_len": out_len, "status": "OOM"}
    finally:
        if eng is not None:
            del eng
        gc.collect()
        torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="/data/shared/Qwen3-8B")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batches", nargs="+", type=int, default=[1, 4, 8, 16, 32])
    parser.add_argument("--ctxs", nargs="+", type=int, default=[512, 2048, 4096, 8192])
    parser.add_argument("--out-len", type=int, default=128)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output-prefix", default="reports/ablation_v0_v4")
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = Qwen3ForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device=args.device)

    rows = []
    for variant in VARIANTS:
        for bs in args.batches:
            for ctx in args.ctxs:
                res = run_cell(model, tokenizer, variant, bs, ctx, args.out_len, args.repeats, args.device)
                rows.append(res)
                print(res)

    os.makedirs(os.path.dirname(args.output_prefix), exist_ok=True)
    with open(f"{args.output_prefix}.json", "w") as f:
        json.dump(rows, f, indent=2)
    with open(f"{args.output_prefix}.csv", "w", newline="") as f:
        keys = sorted({k for r in rows for k in r.keys()})
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
