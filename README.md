# Mini-SGLang

一个从零实现、面向系统级与算子级性能优化的模块化 LLM 推理引擎（在 `Qwen/Qwen3-8B` @ RTX 4090 上验证），涵盖 **Continuous Batching、RadixAttention 前缀缓存、零同步静态显存管理、Triton 融合 Per-token-head INT8 KV Cache（片上实时反量化 PagedAttention + Split-KV）与分档 CUDA Graph**。

---

## 一、 系统架构

```text
User Prompts + SamplingParams
        │
        ▼
┌────────────────────────────────────────────────────────────────────────┐
│                     MiniSGLEngine (minisgl/engine/engine.py)           │
└──────────────────────────────────┬─────────────────────────────────────┘
                                   │
                                   ▼
┌────────────────────────────────────────────────────────────────────────┐
│                   Scheduler (minisgl/scheduler/scheduler.py)           │
│  • Prefill-first Continuous Batching (waiting / running / preemption)  │
│  • RadixCache prefix match + atomic lock_ref pin / rollback            │
│  • Zero-sync GPU scatter into fixed-address StaticPageTable            │
└──────────────────┬───────────────────────────────────┬─────────────────┘
                   │                                   │
                   ▼                                   ▼
┌─────────────────────────────────────┐ ┌────────────────────────────────┐
│   Zero-Sync Memory Subsystem        │ │  ModelRunner & CudaGraphRunner │
│  • GPU-resident int32 free stack    │ │  • Prefill: Eager / cuDNN SDPA │
│  • PagedKVCachePool (BF16)          │ │  • Decode: Bucketed CUDA Graph │
│  • QuantizedKVCachePool (INT8+FP16) │ │    [1, 2, 4, 8, 16, 32] + Pad  │
│  • StaticPageTable [max_reqs+1, L]  │ └───────────────┬────────────────┘
│  • RadixCache (LRU + lock_ref)      │                 │
└─────────────────────────────────────┘                 ▼
                                        ┌────────────────────────────────┐
                                        │   Qwen3ForCausalLM + Triton    │
                                        │  • quant_and_store_kv_kernel   │
                                        │  • paged_attention_decode (+SK)│
                                        │  • On-the-fly SRAM INT8 dequant│
                                        └────────────────────────────────┘
```

---

## 二、 核心实现与技术特点

1. **零同步静态显存管理**（[kv_cache.py](minisgl/memory/kv_cache.py)、[page_table.py](minisgl/memory/page_table.py)）
   - 使用常驻 GPU 的 1D `int32` 空闲栈替换 Python `deque/set`，以 O(1) 张量切片完成分配与释放，消除每步 `list -> GPU` H2D 拷贝。
   - 启动时静态预分配固定地址 `StaticPageTable [max_num_reqs + 1, max_seq_len]`，永久隔离 `dummy_row` 与 `dummy_slot = 0` 供 CUDA Graph Padding 兜底，彻底消除 Decode 期 `.item()` 隐式同步。
2. **真实 INT8 KV Cache 与 Triton 融合算子**（[kv_quant.py](minisgl/kernels/kv_quant.py)、[paged_attention.py](minisgl/kernels/paged_attention.py)）
   - 基于 `Qwen3-8B` 多层 K/V 离群值分析（Layer 17 V 存在 **18.02×** Head 离群值），选定流式友好的 **Per-token-head 对称 INT8**（底层原生 `torch.int8` + 独立 FP16 Scale，仅 1.56% 元数据开销）。
   - `quant_and_store_kv_kernel` 单次融合完成在线量化、Scale 计算与非连续散射写入；`paged_attention_decode_kernel` / `paged_attention_decode_splitk` 按 `BLOCK_N` 读取 INT8 页至 SRAM，在寄存器内实时反量化并结合 Online Softmax 累加，**严禁全量反量化写回 GDDR6X/HBM**。
3. **分档 CUDA Graph**（[cuda_graph_runner.py](minisgl/engine/cuda_graph_runner.py)）
   - 按 `[1, 2, 4, 8, 16, 32]` 分档捕获共享内存池的 `torch.cuda.CUDAGraph`，重放前仅原地 `copy_` 静态输入缓冲并用 dummy slot 补齐。
4. **RadixAttention & 并发安全**（[radix_cache.py](minisgl/memory/radix_cache.py)、[scheduler.py](minisgl/scheduler/scheduler.py)）
   - 压缩前缀树支持任意长度前缀分裂、引用计数加锁（`match_prefix` 后立即 `inc_lock_ref`，容量不足延期/OOM 时对称回滚 `dec_lock_ref`）、并发重复写入去重释放与 LRU 叶子级联驱逐。

---

## 三、 Profiling 对比（Qwen3-8B, B=8, RTX 4090）

基于真实 5 步 Decode PyTorch Profiler Chrome Trace 的 CUDA Stream 区间并集分析（详见 [docs/profiling.md](docs/profiling.md)）：

![Qwen3-8B Decode Profiling Breakdown](docs/assets/profiling_breakdown.png)

| 指标（单步 Decode 均值） | BF16 Baseline (`TorchSDPA` Eager) | INT8 + Triton + CUDA Graph | 改善幅度 |
| :--- | :---: | :---: | :---: |
| **GPU 时间线活跃比例** | **19.15%** | **83.67%** | **4.37×** |
| **GPU Idle Gap（含 Profiler 扰动；无 Profiler 约 71.4 ms）** | **124.91 ms (80.85%)** | **4.18 ms (16.33%)** | **空泡减少 29.9×** |
| **`aten::item` 隐式同步 / 步** | **576 次** | **0 次** | 彻底消除 |
| **`cudaLaunchKernel` / 步** | **4,045 次** | **4 次 + 1 `cudaGraphLaunch`** | **减少 1,011×** |
| **优化后第一瓶颈转移** | CPU 同步与 Launch 风暴 | **GEMM 权重访存占 GPU 时间 83.0% (17.78 ms)** | 逼近 4090 GDDR6X 物理下界 |

---

## 四、 性能消融与 INT8 收益边界

### 4.1 固定 2.00 GiB KV 显存预算实测（`Qwen3-8B` @ RTX 4090, `B=8, prompt≈280, gen=64`）

| 配置阶段 | KV 显存 | 同预算最大 Token 容量 | PagedAttention 单层耗时 (`B=16, L=1024`) | Decode TPOT | 端到端吞吐 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **V1: BF16 Baseline (`TorchSDPA` Eager)** | 2.00 GiB | 14,563 (1.00×) | — | 100.94 ms/tok | 75.6 tok/s |
| **V3: BF16 + Triton + CUDA Graph** | 2.00 GiB | 14,563 (1.00×) | 80.84 µs (830.1 GB/s) | 22.37 ms/tok | 287.4 tok/s (**3.80×**) |
| **V4: INT8 KV + Triton + CUDA Graph** | 2.00 GiB | **28,679 (1.97×)** | **72.65 µs** (1.11× faster) | **22.11 ms/tok** | **290.0 tok/s (3.84×)** |

### 4.2 INT8 收益边界（RTX 4090 GDDR6X 1008 GB/s 物理访存模型）

![INT8 Speedup & RTX 4090 OOM Boundary Heatmap](docs/assets/int8_speedup_heatmap.png)

* **为何短上下文（`B=8, L=512`）INT8 仅提速 1.4%**：`Qwen3-8B` Decode 实际活跃权重（排除稀疏 `embed_tokens`）占 **15.137 GB（14.097 GiB）**，BF16 KV 访存要到 **$B \times L = 102,653$ tokens** 才追平活跃权重访存；在 24 GiB RTX 4090 上，**INT8 的决定性价值是 1.97× 容量**（48 格点实测中直接解锁 BF16 OOM 的 `B=8, L=4096` 与 `B=16, L=2048` 达 **618.2 tok/s**），且在 `B=1, L=4096` 和 `B=4, L=4096` 已实测提速 **5.6%–6.1%**。详见 [docs/benchmark.md](docs/benchmark.md)。

---

## 五、 精度验证
* **Qwen3-0.6B 基线对齐**：单请求与多请求 Continuous Batching + RadixCache 复用均 **100% 逐 token 对齐 HuggingFace `transformers`**。
* **Qwen3-8B 单算子精度**（vs PyTorch FP32 Reference）：Triton BF16 余弦相似度 **0.999999**，Triton INT8（片上反量化）**0.999958**。
* **Qwen3-8B WikiText-2-raw-v1 test PPL**（8 段 × 128 Decode tokens = 1,024 tokens）：`BF16 SDPA = 12.757`、`BF16 Triton = 12.722`（`mean_kl_impl = 0.00106`）、**`INT8 Triton = 12.668`**（`mean_kl_quant = 0.00653`，精度几乎无损）。
* **Split-KV 微基准（RTX 4090 冷 L2）**：`B=1, L=8192` 下 BF16 提速 **5.16×**（513 → 99.3 µs）、INT8 提速 **5.33×**（431 → 80.9 µs），同时实测证实 `B=16, L=1024` 存在 0.85× 负收益。

---

## 六、 已知限制
* 尚未实现 **Chunked Prefill**（长 Prompt Prefill 会阻塞正在 Decode 的请求）与 **Zero-Overhead Async Scheduling**（残余 4.18 ms/step 采样同步空泡）。
* `RMSNorm` / `QK-Norm` / `RoPE` 尚未做 Triton 融合（占优化后 GPU 时间的 12.3%）。
* 多卡 Tensor Parallelism 仅完成 `ColumnParallelLinear` / `RowParallelLinear` 与 `ParallelState` 接口预留，尚未接入多进程 NCCL 驱动。

---

## 七、 深度文档导航
* [docs/profiling.md](docs/profiling.md) —— PyTorch Profiler 深度剖析与瓶颈转移分析
* [docs/benchmark.md](docs/benchmark.md) —— 性能消融、INT8 访存边界模型、Triton 超参负结果与 Split-KV
* [docs/engineering_retrospective.md](docs/engineering_retrospective.md) —— 6 个真实工程排错与性能复盘案例
* [docs/interview_guide.md](docs/interview_guide.md) —— 项目演讲稿 + 架构图 + 30 个高质量系统面试题
* [docs/interview_evidence.md](docs/interview_evidence.md) —— 4 大核心面试案例深度证据手册（含连续 5 问与未验证项诚实声明）
* [docs/resume.md](docs/resume.md) —— 简历描述参考（每条均对应实测与源码）

---

## 八、 环境与复现命令

```bash
# 环境要求: Python >= 3.10, PyTorch >= 2.4 (CUDA), Triton >= 3.0, transformers, safetensors
pip install --no-build-isolation --no-deps -e .

# 1. 运行全量单元测试与 Phase 1 回归测试（CPU 即可运行核心逻辑单测）
PYTHONPATH=. pytest tests/test_phase1_regressions.py tests/test_kv_cache.py tests/test_radix_cache.py tests/test_skeleton.py -v

# 2. 运行全量 GPU 精度对齐与 CUDA Graph 测试
PYTHONPATH=. pytest -v

# 3. 复现 Qwen3-8B KV 离群值分析、Benchmark 与 Chrome Trace 解析
PYTHONPATH=. python3 scripts/profile_kv_outliers.py --model <PATH_TO_QWEN3_8B>
PYTHONPATH=. python3 scripts/run_qwen3_8b_benchmarks.py
python3 scripts/analyze_traces.py
python3 scripts/analyze_int8_boundary.py
```
