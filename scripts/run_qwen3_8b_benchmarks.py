"""End-to-end Qwen3-8B precision eval, Triton tuning, Chrome Trace export, and layered benchmarks.

Loads /data/shared/Qwen3-8B ONCE onto cuda:0 and evaluates:
  1. Triton (BLOCK_N x num_warps) microbenchmark for BF16 & INT8 Decode PagedAttention
  2. Single-op cosine similarity + E2E short/long prompt generation accuracy vs BF16 baseline
  3. Layered performance comparison under identical 2.0 GB KV memory budget:
       (a) BF16 Baseline (TorchSDPA Eager)
       (b) BF16 + Triton PagedAttention + CUDA Graph
       (c) INT8 KV + Triton Fused Quant/Dequant PagedAttention + CUDA Graph
  4. torch.profiler Chrome Trace JSON export (traces/baseline_trace.json & traces/optimized_trace.json)
"""

from __future__ import annotations

import gc
import json
import os
import time

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from minisgl.attention.triton_backend import TritonAttentionBackend
from minisgl.config import AttentionBackendType, EngineConfig, KVCacheDtype, SamplingParams
from minisgl.core.request import Request
from minisgl.engine.engine import MiniSGLEngine
from minisgl.engine.model_runner import ModelRunner
from minisgl.kernels.paged_attention import paged_attention_decode
from minisgl.memory.kv_cache import PagedKVCachePool, QuantizedKVCachePool
from minisgl.memory.page_table import StaticPageTable
from minisgl.models.qwen3 import Qwen3ForCausalLM
from minisgl.scheduler.scheduler import Scheduler

MODEL_PATH = "/data/shared/Qwen3-8B"
DEVICE = "cuda:0"
DTYPE = torch.bfloat16
KV_BUDGET_BYTES = 2 * 1024**3  # 2.0 GiB KV budget


def benchmark_cuda_fn(fn, warmup: int = 10, iters: int = 50) -> float:
    """Return average GPU latency in microseconds using CUDA events."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize(DEVICE)
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize(DEVICE)
    return (start.elapsed_time(end) * 1000.0) / iters  # us


@torch.inference_mode()
def run_triton_hyperparam_sweep() -> dict:
    """Benchmark BLOCK_N x num_warps on Qwen3-8B GQA shape (B=16, seq_len=1024, Hq=32, Hkv=8, D=128)."""
    print("\n=== [1/4] Triton Hyperparameter Sweep (B=16, L=1024, Hq=32, Hkv=8, D=128) ===")
    bs, seq_len, hq, hkv, hd = 16, 1024, 32, 8, 128
    q = torch.randn(bs, hq, hd, dtype=DTYPE, device=DEVICE)
    pt = StaticPageTable(max_num_reqs=bs, max_seq_len=seq_len + 16, device=DEVICE)

    results = {"bf16": [], "int8": []}
    for is_int8, key in [(False, "bf16"), (True, "int8")]:
        if is_int8:
            pool = QuantizedKVCachePool(1, bs * seq_len + 64, hkv, hd, DEVICE, allocate_on_init=True)
        else:
            pool = PagedKVCachePool(1, bs * seq_len + 64, hkv, hd, DTYPE, DEVICE, allocate_on_init=True)

        req_ids = []
        for b in range(bs):
            r = pt.alloc_req_slot()
            req_ids.append(r)
            slots = pool.alloc(seq_len)
            pt.write_prefill(r, 0, slots)
            k = torch.randn(seq_len, hkv, hd, dtype=DTYPE, device=DEVICE)
            v = torch.randn(seq_len, hkv, hd, dtype=DTYPE, device=DEVICE)
            pool.store_kv(0, slots, k, v)

        req_ids_t = torch.tensor(req_ids, dtype=torch.int32, device=DEVICE)
        seq_lens_t = torch.full((bs,), seq_len, dtype=torch.int32, device=DEVICE)
        k_buf, v_buf = pool.get_kv_buffer(0)
        scales = pool.get_kv_scale_buffer(0)
        k_sc, v_sc = scales if scales is not None else (None, None)
        out = torch.empty_like(q)

        # Bytes read per layer: bs * seq_len * 2 * hkv * hd * elem_bytes (+ scales if int8)
        bytes_read = bs * seq_len * 2 * hkv * hd * (1 if is_int8 else 2)
        if is_int8:
            bytes_read += bs * seq_len * 2 * hkv * 2  # fp16 scales

        for block_n in [32, 64, 128]:
            for num_warps in [2, 4, 8]:
                us = benchmark_cuda_fn(
                    lambda bn=block_n, nw=num_warps: paged_attention_decode(
                        q, k_buf, v_buf, pt.table, req_ids_t, seq_lens_t,
                        k_scale_cache=k_sc, v_scale_cache=v_sc,
                        block_n=bn, num_warps=nw, out=out,
                    ),
                    warmup=10,
                    iters=40,
                )
                bw_gbs = (bytes_read / (us * 1e-6)) / 1e9
                entry = {
                    "block_n": block_n,
                    "num_warps": num_warps,
                    "latency_us": round(us, 2),
                    "bandwidth_gbs": round(bw_gbs, 1),
                }
                results[key].append(entry)
                print(f"  [{key.upper():4s}] BLOCK_N={block_n:3d}, num_warps={num_warps} -> {us:6.2f} us ({bw_gbs:5.1f} GB/s)")

        for r in req_ids:
            pt.free_req_slot(r)
        del pool
        torch.cuda.empty_cache()

    best_bf16 = min(results["bf16"], key=lambda x: x["latency_us"])
    best_int8 = min(results["int8"], key=lambda x: x["latency_us"])
    print(f"  Best BF16: {best_bf16}")
    print(f"  Best INT8: {best_int8}")
    return {"sweep": results, "best_bf16": best_bf16, "best_int8": best_int8}


def build_engine_sharing_model(
    model: Qwen3ForCausalLM,
    tokenizer,
    backend_type: AttentionBackendType,
    kv_dtype: KVCacheDtype,
    enable_cuda_graph: bool,
    max_total_tokens: int,
    max_num_reqs: int = 16,
    max_seq_len: int = 1024,
    block_n: int = 64,
    num_warps: int = 4,
) -> MiniSGLEngine:
    cfg = EngineConfig(
        model_path=MODEL_PATH,
        dtype="bfloat16",
        device=DEVICE,
        max_num_reqs=max_num_reqs,
        max_total_tokens=max_total_tokens,
        max_seq_len=max_seq_len,
        enable_radix_cache=False,
        attention_backend=backend_type,
        kv_cache_dtype=kv_dtype,
        enable_cuda_graph=enable_cuda_graph,
        cuda_graph_bs=[1, 2, 4, 8, 16],
    )
    hf_cfg = model.hf_config
    head_dim = getattr(hf_cfg, "head_dim", hf_cfg.hidden_size // hf_cfg.num_attention_heads)

    if kv_dtype == KVCacheDtype.INT8:
        kv_pool = QuantizedKVCachePool(
            num_layers=hf_cfg.num_hidden_layers,
            max_total_tokens=max_total_tokens,
            num_kv_heads=hf_cfg.num_key_value_heads,
            head_dim=head_dim,
            device=DEVICE,
            allocate_on_init=True,
        )
    else:
        kv_pool = PagedKVCachePool(
            num_layers=hf_cfg.num_hidden_layers,
            max_total_tokens=max_total_tokens,
            num_kv_heads=hf_cfg.num_key_value_heads,
            head_dim=head_dim,
            dtype=DTYPE,
            device=DEVICE,
            allocate_on_init=True,
        )

    page_table = StaticPageTable(max_num_reqs=max_num_reqs, max_seq_len=max_seq_len, device=DEVICE)
    scheduler = Scheduler(config=cfg, kv_pool=kv_pool, prefix_cache=None, page_table=page_table)
    runner = ModelRunner(config=cfg, model=model, kv_pool=kv_pool)
    if isinstance(runner.attn_backend, TritonAttentionBackend):
        runner.attn_backend.block_n = block_n
        runner.attn_backend.num_warps = num_warps

    if enable_cuda_graph:
        runner.capture_cuda_graphs(
            page_table=page_table,
            vocab_size=hf_cfg.vocab_size,
            dtype=DTYPE,
        )

    return MiniSGLEngine(config=cfg, scheduler=scheduler, model_runner=runner, tokenizer=tokenizer)


@torch.inference_mode()
def run_precision_eval(model: Qwen3ForCausalLM, tokenizer, best_int8: dict) -> dict:
    """Single-op cosine sim + E2E short & long prompt generation accuracy on Qwen3-8B."""
    print("\n=== [2/4] Precision Verification on Qwen3-8B ===")
    # 2a. Single-op cosine similarity on Qwen3-8B shape
    torch.manual_seed(123)
    bs, sl, hq, hkv, hd = 4, 256, 32, 8, 128
    q = torch.randn(bs, hq, hd, dtype=DTYPE, device=DEVICE)
    pt = StaticPageTable(max_num_reqs=bs, max_seq_len=sl + 8, device=DEVICE)
    bf16_pool = PagedKVCachePool(1, bs * sl + 16, hkv, hd, DTYPE, DEVICE, allocate_on_init=True)
    int8_pool = QuantizedKVCachePool(1, bs * sl + 16, hkv, hd, DEVICE, allocate_on_init=True)

    req_ids = []
    ref_list = []
    for b in range(bs):
        r = pt.alloc_req_slot()
        req_ids.append(r)
        s_bf16 = bf16_pool.alloc(sl)
        s_int8 = int8_pool.alloc(sl)
        pt.write_prefill(r, 0, s_bf16)
        k = torch.randn(sl, hkv, hd, dtype=DTYPE, device=DEVICE)
        v = torch.randn(sl, hkv, hd, dtype=DTYPE, device=DEVICE)
        bf16_pool.store_kv(0, s_bf16, k, v)
        int8_pool.store_kv(0, s_int8, k, v)
        qf = q[b : b + 1].float().transpose(0, 1).unsqueeze(0)
        kf = k.float().transpose(0, 1).unsqueeze(0).repeat_interleave(hq // hkv, dim=1)
        vf = v.float().transpose(0, 1).unsqueeze(0).repeat_interleave(hq // hkv, dim=1)
        ref_list.append(F.scaled_dot_product_attention(qf, kf, vf, is_causal=False).squeeze(0).transpose(0, 1))
    ref = torch.cat(ref_list, dim=0)
    req_t = torch.tensor(req_ids, dtype=torch.int32, device=DEVICE)
    sl_t = torch.full((bs,), sl, dtype=torch.int32, device=DEVICE)

    out_bf16 = paged_attention_decode(q, *bf16_pool.get_kv_buffer(0), pt.table, req_t, sl_t)
    out_int8 = paged_attention_decode(
        q, *int8_pool.get_kv_buffer(0), pt.table, req_t, sl_t,
        *int8_pool.get_kv_scale_buffer(0),
        block_n=best_int8["block_n"], num_warps=best_int8["num_warps"],
    )
    cos_bf16 = F.cosine_similarity(ref.reshape(1, -1), out_bf16.float().reshape(1, -1)).item()
    cos_int8 = F.cosine_similarity(ref.reshape(1, -1), out_int8.float().reshape(1, -1)).item()
    print(f"  Single-op PagedAttention Cosine Sim vs FP32 Ref: BF16={cos_bf16:.6f}, INT8={cos_int8:.6f}")

    del bf16_pool, int8_pool
    torch.cuda.empty_cache()

    # 2b. E2E short + long prompts
    short_prompts = [
        "The capital of France is",
        "15 + 27 =",
        "In Python, the keyword used to define a function is",
        "The chemical symbol for gold is",
        "Water boils at 100 degrees",
        "Newton's second law states that F =",
    ]
    long_prompt = (
        "Background: PagedAttention manages KV cache in non-contiguous physical pages to avoid memory "
        "fragmentation during LLM serving. RadixAttention organizes cached KV prefixes in a radix tree "
        "to reuse common system prompts across concurrent requests. CUDA Graphs capture static GPU "
        "kernel launch sequences to eliminate CPU launch overhead during memory-bound decode.\n"
    ) * 6 + "Summary in one sentence: The three key techniques described above are"

    all_prompts = short_prompts + [long_prompt]
    params = SamplingParams(max_new_tokens=32, temperature=0.0, ignore_eos=True)

    eng_base = build_engine_sharing_model(
        model, tokenizer, AttentionBackendType.TORCH_SDPA, KVCacheDtype.AUTO, False,
        max_total_tokens=4096, max_num_reqs=8, max_seq_len=1024,
    )
    out_base = eng_base.generate(all_prompts, params)
    del eng_base
    gc.collect()
    torch.cuda.empty_cache()

    eng_bf16_opt = build_engine_sharing_model(
        model, tokenizer, AttentionBackendType.TRITON, KVCacheDtype.AUTO, True,
        max_total_tokens=4096, max_num_reqs=8, max_seq_len=1024,
    )
    out_bf16_opt = eng_bf16_opt.generate(all_prompts, params)
    del eng_bf16_opt
    gc.collect()
    torch.cuda.empty_cache()

    eng_int8_opt = build_engine_sharing_model(
        model, tokenizer, AttentionBackendType.TRITON, KVCacheDtype.INT8, True,
        max_total_tokens=4096, max_num_reqs=8, max_seq_len=1024,
        block_n=best_int8["block_n"], num_warps=best_int8["num_warps"],
    )
    out_int8_opt = eng_int8_opt.generate(all_prompts, params)
    del eng_int8_opt
    gc.collect()
    torch.cuda.empty_cache()

    def compare_outputs(ref_outs, cand_outs):
        total_toks, matched_toks, exact_seqs = 0, 0, 0
        details = []
        for idx, (r, c) in enumerate(zip(ref_outs, cand_outs)):
            m = sum(a == b for a, b in zip(r.output_ids, c.output_ids))
            total_toks += len(r.output_ids)
            matched_toks += m
            if r.output_ids == c.output_ids:
                exact_seqs += 1
            details.append({
                "prompt_type": "long" if idx == len(ref_outs) - 1 else f"short_{idx}",
                "prompt_tokens": r.prompt_tokens,
                "token_match": f"{m}/{len(r.output_ids)}",
                "exact_match": r.output_ids == c.output_ids,
                "ref_preview": r.output_text[:60].replace("\n", " "),
                "cand_preview": c.output_text[:60].replace("\n", " "),
            })
        return {
            "token_match_rate": round(matched_toks / total_toks, 4),
            "exact_seq_match": f"{exact_seqs}/{len(ref_outs)}",
            "details": details,
        }

    bf16_cmp = compare_outputs(out_base, out_bf16_opt)
    int8_cmp = compare_outputs(out_base, out_int8_opt)
    print(f"  E2E BF16+Triton+CG vs Baseline: token_match={bf16_cmp['token_match_rate']*100:.2f}%, exact_seq={bf16_cmp['exact_seq_match']}")
    print(f"  E2E INT8+Triton+CG vs Baseline: token_match={int8_cmp['token_match_rate']*100:.2f}%, exact_seq={int8_cmp['exact_seq_match']}")
    return {
        "single_op_cos_bf16": round(cos_bf16, 6),
        "single_op_cos_int8": round(cos_int8, 6),
        "e2e_bf16_opt_vs_baseline": bf16_cmp,
        "e2e_int8_opt_vs_baseline": int8_cmp,
    }


@torch.inference_mode()
def run_layered_benchmark_and_traces(
    model: Qwen3ForCausalLM, tokenizer, best_bf16: dict, best_int8: dict
) -> dict:
    """Compare 3 configs under identical 2.0 GiB KV memory budget + export Chrome Traces."""
    print("\n=== [3/4 & 4/4] Layered Benchmark (2.0 GiB KV Budget) & Chrome Traces ===")
    hf_cfg = model.hf_config
    head_dim = getattr(hf_cfg, "head_dim", hf_cfg.hidden_size // hf_cfg.num_attention_heads)
    bytes_per_tok_bf16 = hf_cfg.num_hidden_layers * 2 * hf_cfg.num_key_value_heads * head_dim * 2
    bytes_per_tok_int8 = (
        hf_cfg.num_hidden_layers * 2 * hf_cfg.num_key_value_heads * head_dim * 1
        + hf_cfg.num_hidden_layers * 2 * hf_cfg.num_key_value_heads * 2
    )
    cap_bf16 = KV_BUDGET_BYTES // bytes_per_tok_bf16  # ~14,563 tokens
    cap_int8 = KV_BUDGET_BYTES // bytes_per_tok_int8  # ~28,678 tokens
    print(f"  2.0 GiB KV Budget -> BF16 capacity={cap_bf16} tokens, INT8 capacity={cap_int8} tokens ({cap_int8/cap_bf16:.2f}x)")

    batch_size = 8
    gen_tokens = 64
    base_prompt = (
        "Explain how modern GPU memory hierarchies (HBM, L2 cache, SRAM, registers) affect "
        "autoregressive LLM decoding latency and how PagedAttention and INT8 KV quantization help. "
    ) * 10
    prompts = [f"[Req {i}] " + base_prompt for i in range(batch_size)]
    params = SamplingParams(max_new_tokens=gen_tokens, temperature=0.0, ignore_eos=True)

    configs = [
        (
            "bf16_baseline",
            AttentionBackendType.TORCH_SDPA,
            KVCacheDtype.AUTO,
            False,
            cap_bf16,
            64,
            4,
            "traces/baseline_qwen3_8b_trace.json",
        ),
        (
            "bf16_triton_cudagraph",
            AttentionBackendType.TRITON,
            KVCacheDtype.AUTO,
            True,
            cap_bf16,
            best_bf16["block_n"],
            best_bf16["num_warps"],
            None,
        ),
        (
            "int8_triton_cudagraph",
            AttentionBackendType.TRITON,
            KVCacheDtype.INT8,
            True,
            cap_int8,
            best_int8["block_n"],
            best_int8["num_warps"],
            "traces/optimized_int8_cudagraph_qwen3_8b_trace.json",
        ),
    ]

    os.makedirs("traces", exist_ok=True)
    bench_results = {}

    for name, backend, kv_dtype, use_cg, cap_tokens, bn, nw, trace_path in configs:
        print(f"\n  Running [{name}] (cap={cap_tokens} tokens, CG={use_cg}, BLOCK_N={bn}, warps={nw})...")
        eng = build_engine_sharing_model(
            model, tokenizer, backend, kv_dtype, use_cg,
            max_total_tokens=cap_tokens, max_num_reqs=16, max_seq_len=1024,
            block_n=bn, num_warps=nw,
        )
        kv_mem_gb = eng.scheduler.kv_pool.memory_bytes() / (1024**3)

        # Warmup
        _ = eng.generate(prompts[:2], SamplingParams(max_new_tokens=4, temperature=0.0, ignore_eos=True))
        torch.cuda.synchronize(DEVICE)

        # Measure Prefill + Decode separately via scheduler/runner loop
        for i, p in enumerate(prompts):
            ids = tokenizer.encode(p)
            eng.scheduler.add_request(Request(f"b-{i}", p, ids, params))

        torch.cuda.synchronize(DEVICE)
        t_start = time.perf_counter()

        # Prefill step
        b_pre = eng.scheduler.get_next_batch()
        assert b_pre is not None and b_pre.is_prefill
        toks = eng.model_runner.forward(b_pre)
        eng.scheduler.update_after_step(b_pre, toks, eos_token_id=None)
        torch.cuda.synchronize(DEVICE)
        t_prefill = time.perf_counter() - t_start

        # Decode steps (measure TPOT & optionally record 5-step Chrome Trace)
        decode_steps = 0
        t_dec_start = time.perf_counter()
        if trace_path is not None:
            # Run 5 warmup decode steps, then profile 5 decode steps, then finish remaining
            for _ in range(5):
                bd = eng.scheduler.get_next_batch()
                toks = eng.model_runner.forward(bd)
                eng.scheduler.update_after_step(bd, toks, eos_token_id=None)
                decode_steps += 1
            torch.cuda.synchronize(DEVICE)

            with torch.profiler.profile(
                activities=[
                    torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA,
                ],
                record_shapes=False,
                with_stack=False,
            ) as prof:
                for _ in range(5):
                    bd = eng.scheduler.get_next_batch()
                    toks = eng.model_runner.forward(bd)
                    eng.scheduler.update_after_step(bd, toks, eos_token_id=None)
                    decode_steps += 1
            torch.cuda.synchronize(DEVICE)
            prof.export_chrome_trace(trace_path)
            print(f"    Exported Chrome trace -> {trace_path}")

            # Reset timer for clean unprofiled TPOT measurement over remaining steps
            torch.cuda.synchronize(DEVICE)
            t_dec_start = time.perf_counter()
            clean_steps = 0
            while eng.scheduler.has_unfinished_requests():
                bd = eng.scheduler.get_next_batch()
                toks = eng.model_runner.forward(bd)
                eng.scheduler.update_after_step(bd, toks, eos_token_id=None)
                clean_steps += 1
                decode_steps += 1
            torch.cuda.synchronize(DEVICE)
            t_dec_clean = time.perf_counter() - t_dec_start
            tpot_ms = (t_dec_clean / clean_steps) * 1000.0
            total_time_est = t_prefill + (tpot_ms / 1000.0) * (gen_tokens - 1)
        else:
            while eng.scheduler.has_unfinished_requests():
                bd = eng.scheduler.get_next_batch()
                toks = eng.model_runner.forward(bd)
                eng.scheduler.update_after_step(bd, toks, eos_token_id=None)
                decode_steps += 1
            torch.cuda.synchronize(DEVICE)
            t_dec_clean = time.perf_counter() - t_dec_start
            tpot_ms = (t_dec_clean / decode_steps) * 1000.0
            total_time_est = t_prefill + t_dec_clean

        total_gen_toks = batch_size * gen_tokens
        throughput = total_gen_toks / total_time_est
        decode_throughput = (batch_size * 1000.0) / tpot_ms

        bench_results[name] = {
            "kv_mem_gb": round(kv_mem_gb, 3),
            "max_kv_tokens": cap_tokens,
            "prefill_ms": round(t_prefill * 1000.0, 2),
            "decode_tpot_ms": round(tpot_ms, 2),
            "decode_throughput_tok_s": round(decode_throughput, 1),
            "e2e_throughput_tok_s": round(throughput, 1),
        }
        print(
            f"    KV={kv_mem_gb:.2f} GiB (cap={cap_tokens}), "
            f"TPOT={tpot_ms:.2f} ms/tok, Decode={decode_throughput:.1f} tok/s, E2E={throughput:.1f} tok/s"
        )

        del eng
        gc.collect()
        torch.cuda.empty_cache()

    return bench_results


def main() -> None:
    t0 = time.perf_counter()
    print(f"Loading {MODEL_PATH} onto {DEVICE} (fast meta-device loader)...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, local_files_only=True)
    model = Qwen3ForCausalLM.from_pretrained(MODEL_PATH, dtype=DTYPE, device=DEVICE)
    print(f"Loaded Qwen3-8B in {time.perf_counter() - t0:.2f}s!")

    sweep_res = run_triton_hyperparam_sweep()
    prec_res = run_precision_eval(model, tokenizer, sweep_res["best_int8"])
    bench_res = run_layered_benchmark_and_traces(
        model, tokenizer, sweep_res["best_bf16"], sweep_res["best_int8"]
    )

    out_path = "reports/qwen3_8b_benchmark_results.json"
    os.makedirs("reports", exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(
            {
                "model": MODEL_PATH,
                "gpu": torch.cuda.get_device_name(0),
                "triton_sweep": sweep_res,
                "precision": prec_res,
                "layered_benchmark": bench_res,
            },
            f,
            indent=2,
        )
    print(f"\nAll Qwen3-8B benchmarks & traces complete! Saved -> {out_path}")


if __name__ == "__main__":
    main()
