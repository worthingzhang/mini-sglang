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

## Phase 2: Deep Profiling — DONE (PyTorch Profiler Trace Quantitative Analysis)
- Wrote `scripts/analyze_traces.py` to parse real `Qwen3-8B` Chrome Traces (`traces/baseline_qwen3_8b_trace.json` & `traces/optimized_int8_cudagraph_qwen3_8b_trace.json`) via CUDA stream interval union (not trace file size).
- Key measured findings (`Qwen3-8B`, `B=8`, 5 Decode steps):
  - GPU Utilization jumped **19.15% → 83.67%**; GPU Idle Gap dropped **124.91 ms → 4.18 ms (29.9×)**.
  - `aten::item` implicit syncs: **576/step → 0/step**; `cudaStreamSynchronize`: **581 → 5/step**; `cudaLaunchKernel`: **4,045 → 4/step + 1 `cudaGraphLaunch`**.
  - Post-optimization GPU busy (21.42 ms/step) shifted to: **GEMM 83.0% (17.78 ms)**, **Norm/RoPE/Elementwise 12.3% (2.63 ms)**, **Triton INT8 Attention 4.4% (0.95 ms)**, **Triton INT8 Quant+Store 0.25% (0.053 ms)**.
- Generated `docs/assets/profiling_breakdown.png`, `reports/profiling_analysis.json`, and `docs/profiling.md`.
- Note: `nsys`/`ncu` binaries are present (`/usr/local/cuda/bin/`), blocked from live capture while all 8 GPUs are occupied by other users.

## Phase 3, 4, 5, 6: Analytical INT8 Boundary, Split-KV Kernel, & Benchmark/Eval Suite — DONE (Code + Calibrated Analysis)
- **Phase 4 (INT8 Boundary)**: Built `scripts/analyze_int8_boundary.py` calibrated to RTX 4090 GDDR6X (1008 GB/s) and real `Qwen3-8B` data (`B=8, L=340` prediction within 0.6% of measured `22.37 vs 22.11 ms`). Generated `docs/assets/int8_speedup_heatmap.png` and `docs/assets/kv_vs_weight_traffic.png`. Proved BF16 KV==Weight crossover at `119,275` active tokens and highlighted 24 GiB capacity advantage.
- **Phase 5 (Triton Optimization)**: Implemented two-stage `paged_attention_decode_splitk` (Stage 1 Split-KV + Stage 2 LSE Reduce) in `minisgl/kernels/paged_attention.py` to saturate 128 SMs at low batch / long context, plus hot/cold L2 flush microbenchmark `scripts/bench_triton_kernels.py`.
- **Phase 3 & 6 (Ablation & PPL)**: Added unified `scripts/run_ablation_v0_v4.py` and `scripts/eval_precision_ppl.py` (separating Attention impl delta from INT8 quant delta on local `fineweb-edu`).
- Wrote `docs/benchmark.md` consolidating all measured data, analytical models, negative results, and honest GPU occupancy status.

## Phase 7, 8, 9: Retrospective, Interview Guide, README & Resume — DONE
- **Phase 7**: Wrote `docs/engineering_retrospective.md` with 6 real, verified engineering cases (RoPE `inv_freq` bf16 downgrade, Qwen3-8B 216s→5.34s meta-device OOM fix, Phase 1 prefix eviction race, FP16 scale underflow + page_table bounds/leak, 80.85% GPU Idle Gap profiling, INT8 short-context 1.16% & Triton negative results).
- **Phase 8**: Wrote `docs/interview_guide.md` (30s/2m/5m pitches, full request lifecycle, architecture diagram, top 3 hard problems & perf wins, real failures, vLLM/SGLang comparison, production gaps, 1-week plan, and 30 deep engineering Q&A).
- **Phase 9**: Rewrote `README.md` for technical interviewers, wrote `docs/resume.md`, fixed all local `file://` absolute links and corrected `HBM` -> `GDDR6X` in `reports/interview_artifacts.md`.

## Final Acceptance Phase (Audited & Live P0/P1 GPU Runs Completed) — DONE
- **Step 1**: Pushed `phase2-engineering-deepdive` cleanly to `origin/phase2-engineering-deepdive` (`main` untouched, zero >1MB files/weights/traces).
- **Step 2 (Rigorous Audit)**:
  - Fixed GB vs GiB unit precision & excluded sparse `embed_tokens` (`1,244,659,712 B`): exact active Decode weights = `15,136,811,008 B` (`15.137 GB` / `14.097 GiB`), exact BF16 crossover = `102,653` tokens (INT8 = `202,147`).
  - Explicitly distinguished 4 hardware utilization metrics (`GPU Timeline Active Ratio` vs `SM Occupancy` vs `Compute Throughput` vs `DRAM Bandwidth`).
  - Quantified Eager PyTorch Profiler CPU perturbation (`53.56 ms/step`) explaining `100.94 ms` unprofiled TPOT vs `124.91 ms` Profiling Idle Gap.
  - Replaced in-sample check with 9-shape independent out-of-sample validation (BF16 7.14% / INT8 5.74% mean error; 17.76% at `B=1, L=4096` explained by SM under-utilization without Split-KV).
- **Step 3 (Live P0/P1 GPU Experiments on Idle GPU 0 & GPU 1)**:
  - **V1–V4 48-cell Ablation (`out_len=128`)**: Completed (`reports/ablation_v0_v4.json/.csv`). Proved BF16 OOM → INT8 OK at `B=8, L=4096` (278.2 tok/s) and `B=16, L=2048` (618.2 tok/s).
  - **Split-KV Correctness + Cold/Hot L2 + `num_splits` Sweep**: 4/4 GPU tests PASS; `5.16×` BF16 / `5.33×` INT8 speedup at `B=1, L=8192` Cold L2 (`num_splits=8` optimal U-curve); `0.85×–0.88×` negative result at `B=16, L=1024` Hot L2.
  - **WikiText-2-raw-v1 test PPL & KL (8 passages × 128 Decode tokens = 1,024 tokens)**: `BF16 SDPA = 12.757`, `BF16 Triton = 12.722` (`mean_kl_impl=0.00106`), `INT8 Triton = 12.668` (`mean_kl_quant=0.00653`).
  - **Pending (Blocked by Environment)**: `ncu` hardware counters (`ERR_NVGPUCTRPERM`), FlashInfer/FlashAttention comparison (not installed).
- **Step 4**: Created `docs/interview_evidence.md` (4 deep-dive interview cases × 5 follow-up questions each, strict fact vs analysis vs speculation separation).
