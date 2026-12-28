"""Phase 5: Standalone Triton PagedAttention Microbenchmark (Hot vs Cold L2 Cache + Split-KV).

Measures:
- BF16 vs INT8 vs Split-KV (`num_splits=8`) across (B, L) regimes
- Hot L2 cache vs Cold L2 cache (128 MiB L2 flush buffer before every iteration)
- Effective payload bandwidth vs GDDR6X 1008 GB/s theoretical peak
"""

from __future__ import annotations

import argparse
import json
import os

import torch

from minisgl.kernels.paged_attention import paged_attention_decode, paged_attention_decode_splitk
from minisgl.memory.kv_cache import PagedKVCachePool, QuantizedKVCachePool
from minisgl.memory.page_table import StaticPageTable


def bench_kernel(fn, cold_cache: bool, device: str, warmup: int = 10, iters: int = 50) -> float:
    flush_buf = torch.empty(32 * 1024 * 1024, dtype=torch.int32, device=device) if cold_cache else None
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize(device)

    latencies = []
    for _ in range(iters):
        if flush_buf is not None:
            flush_buf.zero_()
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize(device)
        latencies.append(s.elapsed_time(e) * 1000.0)
    latencies.sort()
    return latencies[len(latencies) // 2]  # Median us


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", default="reports/triton_microbench.json")
    args = parser.parse_args()

    hq, hkv, hd = 32, 8, 128
    cases = [(1, 2048), (1, 8192), (4, 2048), (16, 1024)]
    results = []

    for bs, seq_len in cases:
        q = torch.randn(bs, hq, hd, dtype=torch.bfloat16, device=args.device)
        pt = StaticPageTable(bs, seq_len + 16, args.device)
        req_ids = [pt.alloc_req_slot() for _ in range(bs)]
        req_t = torch.tensor(req_ids, dtype=torch.int32, device=args.device)
        sl_t = torch.full((bs,), seq_len, dtype=torch.int32, device=args.device)
        out = torch.empty_like(q)

        for is_int8, label in [(False, "bf16"), (True, "int8")]:
            pool = (
                QuantizedKVCachePool(1, bs * seq_len + 32, hkv, hd, args.device, allocate_on_init=True)
                if is_int8
                else PagedKVCachePool(1, bs * seq_len + 32, hkv, hd, torch.bfloat16, args.device, allocate_on_init=True)
            )
            for r in req_ids:
                slots = pool.alloc(seq_len)
                pt.write_prefill(r, 0, slots)
                pool.store_kv(
                    0, slots,
                    torch.randn(seq_len, hkv, hd, dtype=torch.bfloat16, device=args.device),
                    torch.randn(seq_len, hkv, hd, dtype=torch.bfloat16, device=args.device),
                )
            k_buf, v_buf = pool.get_kv_buffer(0)
            sc = pool.get_kv_scale_buffer(0)
            k_sc, v_sc = sc if sc is not None else (None, None)
            payload_bytes = bs * seq_len * 2 * hkv * (hd * (1 if is_int8 else 2) + (2 if is_int8 else 0))

            for cold in [False, True]:
                us_std = bench_kernel(
                    lambda: paged_attention_decode(q, k_buf, v_buf, pt.table, req_t, sl_t, k_sc, v_sc, out=out),
                    cold_cache=cold, device=args.device,
                )
                us_spk = bench_kernel(
                    lambda: paged_attention_decode_splitk(q, k_buf, v_buf, pt.table, req_t, sl_t, k_sc, v_sc, num_splits=8, out=out),
                    cold_cache=cold, device=args.device,
                )
                entry = {
                    "bs": bs, "seq_len": seq_len, "dtype": label,
                    "cache": "cold" if cold else "hot",
                    "std_us": round(us_std, 2),
                    "splitk8_us": round(us_spk, 2),
                    "splitk_speedup": round(us_std / us_spk, 2),
                    "std_eff_bw_gbs": round((payload_bytes / (us_std * 1e-6)) / 1e9, 1),
                    "splitk_eff_bw_gbs": round((payload_bytes / (us_spk * 1e-6)) / 1e9, 1),
                }
                results.append(entry)
                print(entry)
            del pool
            torch.cuda.empty_cache()

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
