"""Quantitative Chrome Trace analyzer for PyTorch Profiler traces (Phase 2).

Parses real Qwen3-8B Decode Chrome Traces to compute:
- Exact wall-clock span vs merged GPU kernel active time -> true GPU Idle Gap %
- CUDA Runtime call counts & times (cudaLaunchKernel, cudaStreamSynchronize, cudaMemcpyAsync, cudaGraphLaunch)
- CPU op hotspots (.item()/_local_scalar_dense, repeat_interleave, index, copy_)
- GPU kernel category breakdown (GEMM/GEMV, Attention, KV Quant/Store, Elementwise/Norm/RoPE, Memcpy)
- Generates docs/assets/profiling_breakdown.png and reports/profiling_analysis.json
"""

from __future__ import annotations

import json
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def merge_intervals(intervals: list[tuple[float, float]]) -> float:
    """Return total merged duration of potentially overlapping [start, end] intervals."""
    if not intervals:
        return 0.0
    intervals.sort(key=lambda x: x[0])
    total = 0.0
    cur_s, cur_e = intervals[0]
    for s, e in intervals[1:]:
        if s <= cur_e:
            if e > cur_e:
                cur_e = e
        else:
            total += cur_e - cur_s
            cur_s, cur_e = s, e
    total += cur_e - cur_s
    return total


def classify_gpu_kernel(name: str) -> str:
    n = name.lower()
    if any(k in n for k in ("gemm", "gemv", "nvjet", "cutlass", "cublas", "sgemm", "hgemm", "splitk")):
        return "GEMM / Linear"
    if any(k in n for k in ("paged_attention", "fmha", "flash", "sdpa", "attention", "cudnn_generated_fort_sdpa")):
        return "Attention"
    if any(k in n for k in ("quant_and_store_kv", "store_kv", "index_elementwise", "scatter")):
        return "KV Quant / Gather-Scatter"
    if any(k in n for k in ("memcpy", "memset")):
        return "Memcpy / Memset"
    if any(k in n for k in ("argmax", "topk", "sort")):
        return "Sampling"
    return "Norm / RoPE / Elementwise"


def analyze_trace(path: str, num_steps: int = 5) -> dict:
    with open(path, "r") as f:
        data = json.load(f)
    events = data.get("traceEvents", [])

    gpu_intervals: list[tuple[float, float]] = []
    all_ts: list[float] = []
    gpu_cat_us: dict[str, float] = defaultdict(float)
    gpu_cat_count: dict[str, int] = defaultdict(int)
    top_gpu_kernels: dict[str, list[float]] = defaultdict(list)

    cuda_rt_us: dict[str, float] = defaultdict(float)
    cuda_rt_count: dict[str, int] = defaultdict(int)

    cpu_op_us: dict[str, float] = defaultdict(float)
    cpu_op_count: dict[str, int] = defaultdict(int)

    for ev in events:
        if ev.get("ph") != "X":
            continue
        ts = ev.get("ts")
        dur = ev.get("dur")
        if ts is None or dur is None or dur <= 0:
            continue
        cat = ev.get("cat", "")
        name = ev.get("name", "")

        if cat in ("kernel", "gpu_memcpy", "gpu_memset"):
            gpu_intervals.append((ts, ts + dur))
            all_ts.extend([ts, ts + dur])
            kcat = classify_gpu_kernel(name)
            gpu_cat_us[kcat] += dur
            gpu_cat_count[kcat] += 1
            top_gpu_kernels[name].append(dur)
        elif cat == "cuda_runtime":
            all_ts.extend([ts, ts + dur])
            cuda_rt_us[name] += dur
            cuda_rt_count[name] += 1
        elif cat == "cpu_op":
            all_ts.extend([ts, ts + dur])
            cpu_op_us[name] += dur
            cpu_op_count[name] += 1

    wall_us = (max(all_ts) - min(all_ts)) if all_ts else 0.0
    gpu_busy_us = merge_intervals(gpu_intervals)
    gpu_idle_us = max(0.0, wall_us - gpu_busy_us)
    gpu_util_pct = (gpu_busy_us / wall_us * 100.0) if wall_us > 0 else 0.0

    # Top 10 GPU kernels by total time
    top_k = sorted(
        [(k, sum(v) / 1000.0, len(v)) for k, v in top_gpu_kernels.items()],
        key=lambda x: x[1],
        reverse=True,
    )[:10]

    # Key CPU ops of interest
    key_cpu_ops = {}
    for op in [
        "aten::_local_scalar_dense",
        "aten::item",
        "aten::index",
        "aten::repeat_interleave",
        "aten::scaled_dot_product_attention",
        "aten::copy_",
        "aten::cat",
        "aten::mm",
        "aten::matmul",
        "aten::to",
        "aten::contiguous",
    ]:
        if cpu_op_count[op] > 0:
            key_cpu_ops[op] = {
                "count_5steps": cpu_op_count[op],
                "count_per_step": round(cpu_op_count[op] / num_steps, 1),
                "total_ms": round(cpu_op_us[op] / 1000.0, 2),
                "per_step_ms": round(cpu_op_us[op] / 1000.0 / num_steps, 2),
            }

    key_rt = {}
    for rt in [
        "cudaLaunchKernel",
        "cudaGraphLaunch",
        "cudaStreamSynchronize",
        "cudaMemcpyAsync",
        "cudaDeviceSynchronize",
    ]:
        if cuda_rt_count[rt] > 0:
            key_rt[rt] = {
                "count_5steps": cuda_rt_count[rt],
                "count_per_step": round(cuda_rt_count[rt] / num_steps, 1),
                "total_ms": round(cuda_rt_us[rt] / 1000.0, 2),
                "per_step_ms": round(cuda_rt_us[rt] / 1000.0 / num_steps, 2),
            }

    return {
        "trace_path": path,
        "num_steps": num_steps,
        "total_wall_ms": round(wall_us / 1000.0, 2),
        "per_step_wall_ms": round(wall_us / 1000.0 / num_steps, 2),
        "gpu_busy_ms": round(gpu_busy_us / 1000.0, 2),
        "per_step_gpu_busy_ms": round(gpu_busy_us / 1000.0 / num_steps, 2),
        "gpu_idle_ms": round(gpu_idle_us / 1000.0, 2),
        "per_step_gpu_idle_ms": round(gpu_idle_us / 1000.0 / num_steps, 2),
        "gpu_util_pct": round(gpu_util_pct, 2),
        "gpu_idle_pct": round(100.0 - gpu_util_pct, 2),
        "total_gpu_kernels_5steps": sum(gpu_cat_count.values()),
        "gpu_category_per_step_ms": {
            k: round(v / 1000.0 / num_steps, 3) for k, v in sorted(gpu_cat_us.items(), key=lambda x: -x[1])
        },
        "gpu_category_counts_per_step": {
            k: round(v / num_steps, 1) for k, v in sorted(gpu_cat_count.items(), key=lambda x: -x[1])
        },
        "cuda_runtime": key_rt,
        "key_cpu_ops": key_cpu_ops,
        "top_10_gpu_kernels": [
            {"name": n[:90], "total_ms_5steps": round(ms, 2), "count_5steps": c}
            for n, ms, c in top_k
        ],
    }


def make_charts(base: dict, opt: dict) -> None:
    os.makedirs("docs/assets", exist_ok=True)

    # Chart 1: Per-step Decode Wall-Clock Breakdown (ms)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    labels = ["BF16 Baseline\n(TorchSDPA Eager)", "INT8 + Triton\n+ CUDA Graph"]
    cats = [
        ("GEMM / Linear", "#2563eb"),
        ("Attention", "#16a34a"),
        ("KV Quant / Gather-Scatter", "#f59e0b"),
        ("Norm / RoPE / Elementwise", "#8b5cf6"),
        ("GPU Idle Gap (CPU Overhead)", "#ef4444"),
    ]

    x = np.arange(len(labels))
    bottom = np.zeros(len(labels))
    for cname, color in cats:
        if cname.startswith("GPU Idle"):
            vals = np.array([base["per_step_gpu_idle_ms"], opt["per_step_gpu_idle_ms"]])
        else:
            vals = np.array([
                base["gpu_category_per_step_ms"].get(cname, 0.0),
                opt["gpu_category_per_step_ms"].get(cname, 0.0),
            ])
        ax1.bar(x, vals, width=0.5, bottom=bottom, label=cname, color=color, alpha=0.9)
        bottom += vals

    for idx, total in enumerate([base["per_step_wall_ms"], opt["per_step_wall_ms"]]):
        ax1.text(idx, total + 2.0, f"{total:.1f} ms/step", ha="center", va="bottom", fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("Per-Step Decode Latency (ms)")
    ax1.set_title("Qwen3-8B (B=8) Decode Step Breakdown\n(Real PyTorch Profiler Trace)")
    ax1.legend(loc="upper right", fontsize=8)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)

    # Chart 2: GPU Utilization & Launch Overhead Comparison
    metrics = ["GPU Active\nTime (%)", "GPU Idle\nGap (%)"]
    b_vals = [base["gpu_util_pct"], base["gpu_idle_pct"]]
    o_vals = [opt["gpu_util_pct"], opt["gpu_idle_pct"]]
    x2 = np.arange(len(metrics))
    w = 0.32
    r1 = ax2.bar(x2 - w / 2, b_vals, w, label="BF16 Baseline (Eager)", color="#ef4444", alpha=0.85)
    r2 = ax2.bar(x2 + w / 2, o_vals, w, label="INT8 + Triton + CUDA Graph", color="#2563eb", alpha=0.85)
    for bar in list(r1) + list(r2):
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f}%", ha="center", fontsize=9, fontweight="bold")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(metrics)
    ax2.set_ylim(0, 112)
    ax2.set_ylabel("Percentage of Wall-Clock Time (%)")
    ax2.set_title("GPU Utilization vs CPU Launch Idle Gap\n(Measured from Merged CUDA Stream Intervals)")
    ax2.legend(loc="upper center", fontsize=8)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig("docs/assets/profiling_breakdown.png", dpi=160)
    plt.close()
    print("Saved chart -> docs/assets/profiling_breakdown.png")


def main() -> None:
    base = analyze_trace("traces/baseline_qwen3_8b_trace.json", num_steps=5)
    opt = analyze_trace("traces/optimized_int8_cudagraph_qwen3_8b_trace.json", num_steps=5)

    out = {"baseline": base, "optimized": opt}
    os.makedirs("reports", exist_ok=True)
    with open("reports/profiling_analysis.json", "w") as f:
        json.dump(out, f, indent=2)

    print("=== BASELINE (5 Decode Steps, Qwen3-8B, B=8) ===")
    print(json.dumps({k: v for k, v in base.items() if k != "top_10_gpu_kernels"}, indent=2))
    print("\n=== OPTIMIZED (INT8 + Triton + CUDA Graph, 5 Decode Steps, Qwen3-8B, B=8) ===")
    print(json.dumps({k: v for k, v in opt.items() if k != "top_10_gpu_kernels"}, indent=2))

    make_charts(base, opt)


if __name__ == "__main__":
    main()
