# Phase 2 Engineering Progress Log

- **Branch**: `phase2-engineering-deepdive` (branched from `main` @ `bec08a1`)
- **Server GPU Status (2026-12-28)**:
  - GPU 0 (RTX 4090): 19,609 / 24,564 MiB used by another user's active job (93% util, 4,473 MiB free).
  - GPUs 1–7 (RTX 4090): ~23,000 / 24,564 MiB used (~1,000 MiB free).
  - Per constraint (*only use idle, permitted GPUs; never disturb other jobs*), all heavy `Qwen3-8B` GPU runs wait for an idle GPU; CPU-only verification, real Chrome Trace parsing (`traces/*.json`), analytical modeling, kernel implementation, and engineering docs proceed immediately.

---

## Phase 1: Code Audit, Correctness Fixes & Regression Tests — DONE
- **Audit scope**: `scheduler.py`, `radix_cache.py`, `kv_cache.py`, `page_table.py`, `cuda_graph_runner.py`, `kv_quant.py`, `paged_attention.py`, `triton_backend.py`, `model_runner.py`.
- **5 Real Bugs Found, Reproduced (6/6 tests failed pre-fix), Fixed, and Verified (23/23 CPU tests pass)**:
  1. **Prefix Eviction Race (`scheduler.py`)**: `match_prefix()` -> `_ensure_kv_capacity()` -> `inc_lock_ref()` allowed `evict()` to evict the just-matched prefix node, causing slot aliasing (`[4, 3, 2, 1, 3, 2, 1]`). Fixed by pinning `inc_lock_ref()` immediately after `match_prefix()` and rolling back `dec_lock_ref()` on deferral or OOM.
  2. **`StaticPageTable` Sequence Length Overflow & Resource Leak (`scheduler.py`, `page_table.py`)**:
     - Prefill `len(full_tokens) > max_seq_len` failed *after* allocating KV slots, page table row, and `lock_ref`, leaking all three. Fixed by validating before admission.
     - Decode `total_len > max_seq_len` lacked bounds checks and would index `page_table` out of bounds. Fixed in `update_after_step` by marking `FINISHED_LENGTH` at `max_seq_len`.
     - `StaticPageTable.free_req_slot` lacked double-free detection. Added `_active_rows` guard.
  3. **FP16 Scale Underflow to `0.0` (`kv_quant.py`, `kv_cache.py`)**: Clamping scale to `1e-8` underflowed to `0.0` in FP16 (min positive subnormal `5.96e-8`). Raised clamp floor to `1e-5`.
  4. **Online Softmax `NaN` on Empty / All-Masked Tiles (`paged_attention.py`)**: Guarded `m_ij == -inf` (`safe_m_ij`, `alpha`) and `l_i == 0` division.
  5. **CUDA Graph + `TORCH_SDPA` Misconfiguration (`model_runner.py`)**: Added explicit `ValueError` guard before stream capture since `TorchSDPABackend` uses `.item()` sync.

## Next
- **Phase 2**: Deep quantitative analysis of the real `Qwen3-8B` Chrome Traces (`traces/baseline_qwen3_8b_trace.json` & `traces/optimized_int8_cudagraph_qwen3_8b_trace.json`), generate breakdown charts, and write `docs/profiling.md`. Check `nsys`/`ncu` capability and GPU availability.
