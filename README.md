# Mini-SGLang

A clean, modular, and extensible LLM inference engine built from scratch (inspired by `zero-to-sglang` and production SGLang).

## Architecture Overview

```text
User Request (prompt + SamplingParams)
        │
        ▼
┌────────────────────────────────────────────────────────────────┐
│                   MiniSGLEngine (engine/engine.py)             │
└───────────────────────────────┬────────────────────────────────┘
                                │
                                ▼
┌────────────────────────────────────────────────────────────────┐
│                 Scheduler (scheduler/scheduler.py)             │
│  • Continuous Batching (waiting / running queues)              │
│  • Prefix Cache lookup via RadixCache (memory/radix_cache.py)  │
└───────────────┬───────────────────────────────┬────────────────┘
                │                               │
                ▼                               ▼
┌───────────────────────────────┐ ┌──────────────────────────────┐
│  KV Cache Pool (memory/)      │ │  ModelRunner (engine/)       │
│  • Paged physical slot alloc  │ │  • Prefill / Decode forward  │
│  • Extensible for FP8/INT8 KV │ │  • Extensible for CUDA Graph │
└───────────────────────────────┘ └──────────────┬───────────────┘
                                                 │
                                                 ▼
                                  ┌──────────────────────────────┐
                                  │  Models & Layers             │
                                  │  • AttentionBackend (ABC)    │
                                  │  • Distributed / TP (stub)   │
                                  └──────────────────────────────┘
```

## Reserved Extension Points

| Direction | Extension Point | Files |
| :--- | :--- | :--- |
| **A. Custom Kernels & CUDA Graph** | `AttentionBackend` ABC + `ModelRunner` capture hook | `minisgl/attention/base.py`, `minisgl/engine/model_runner.py` |
| **B. KV Cache Quantization** | `BaseKVCachePool` (`kv_cache_dtype`, `store_kv` / `get_kv`) | `minisgl/memory/kv_cache.py`, `minisgl/config.py` |
| **C. Multi-GPU Tensor Parallelism** | `ParallelState` + `Column/RowParallelLinear` | `minisgl/distributed/parallel_state.py`, `minisgl/layers/linear.py` |
| **D. Speculative Decoding / PD Disaggregation** | `ForwardMode` (`PREFILL`/`DECODE`/`VERIFY`) + KV transfer hook | `minisgl/core/batch.py`, `minisgl/scheduler/scheduler.py` |

## Quick Start

```bash
# Install in editable mode (without reinstalling torch)
pip install --no-build-isolation --no-deps -e .

# Run tests
pytest
```
