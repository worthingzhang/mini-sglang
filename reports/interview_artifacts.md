# Mini-SGLang 工程改造与性能实验报告（Qwen3-8B）

> **硬件环境**：NVIDIA GeForce RTX 4090 (24 GB, 理论 HBM 带宽 1008 GB/s)  
> **验证模型**：`Qwen/Qwen3-8B`（36 层，32 Q Heads / 8 KV Heads / GQA 4:1，Head Dim = 128，BF16 权重 ≈ 16.4 GB）  
> **核心改造**：零同步 GPU 常驻空闲栈 + 固定地址 `StaticPageTable` + 真实 INT8 KV Cache（Per-token-head 融合写入 + Triton 片上实时反量化 PagedAttention）+ 分档 `CUDA Graph`

---

## 一、 核心架构改造总览

| 改造模块 | 改造前（Baseline） | 改造后（Optimized） | 关键文件 |
| :--- | :--- | :--- | :--- |
| **KV 空闲槽位管理** | Python `deque` + `set`，每次 `alloc()` 触发 `list -> GPU` H2D 拷贝 | 常驻 GPU 1D `int32` 栈 + CPU 栈顶指针，O(1) 张量切片分配/释放，零 H2D/D2H 同步 | [kv_cache.py](file:///data/zc/minisglang/minisgl/memory/kv_cache.py) |
| **逻辑→物理页表** | 每步动态构造 `req_to_token` Tensor，Attention 内循环 `.item()` 同步 | 引擎启动时预分配固定地址 `StaticPageTable [max_reqs+1, max_seq_len]`，保留 `dummy_row` 与 `dummy_slot=0` 供 CUDA Graph Padding | [page_table.py](file:///data/zc/minisglang/minisgl/memory/page_table.py) |
| **INT8 KV Cache 写入** | BF16 存储（144 KB/token） | `QuantizedKVCachePool` 底层原生 `torch.int8` + 独立 FP16 Scale（73.1 KB/token）；单次 Triton 融合算子 `quant_and_store_kv_kernel` 完成在线量化、Scale 计算与非连续散射写入 | [kv_quant.py](file:///data/zc/minisglang/minisgl/kernels/kv_quant.py) |
| **Decode Attention** | Python 循环逐请求 gather + `F.scaled_dot_product_attention` | Triton `paged_attention_decode_kernel` 按 `BLOCK_N` 读取非连续 INT8 页至 SRAM，寄存器内实时乘 Scale 反量化 + Online Softmax（严禁全量反量化写回 HBM） | [paged_attention.py](file:///data/zc/minisglang/minisgl/kernels/paged_attention.py) |
| **Decode 执行图** | Eager 逐算子发射，36 层 CPU Launch 空泡严重 | 分档 `CudaGraphRunner`（`[1, 2, 4, 8, 16, 32]`），重放前仅原地 `copy_` 静态输入缓冲区，未满档位用 `dummy_row` / `dummy_slot=0` 补齐 | [cuda_graph_runner.py](file:///data/zc/minisglang/minisgl/engine/cuda_graph_runner.py) |

---

## 二、 精度验证（KV 离群值分析 + 单算子 + 端到端 Qwen3-8B）

### 2.1 Qwen3-8B 多层 K/V 离群值分布与量化粒度对比
通过插桩脚本 [profile_kv_outliers.py](file:///data/zc/minisglang/scripts/profile_kv_outliers.py) 采集 `Qwen3-8B` 在 501-token 长文本下早/中/晚 5 层（Layer 0, 8, 17, 26, 35）的 Post-RoPE K/V 张量分布（原始数据见 [kv_outlier_profile.json](file:///data/zc/minisglang/reports/kv_outlier_profile.json)）：

| Layer | Tensor | >6σ 离群比例 | Head Max 比值 | Channel Max 比值 | Per-tensor 余弦相似度 | Per-head 余弦相似度 | **Per-token-head 余弦相似度** |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Layer 0 | K | 0.714% | 2.07× | 133.17× | 0.999336 | 0.999562 | **0.999697** |
| Layer 0 | V | 0.201% | 1.88× | 4.55× | 0.999652 | 0.999768 | **0.999932** |
| Layer 8 | K | 0.707% | 1.59× | 28.23× | 0.999397 | 0.999589 | **0.999772** |
| Layer 8 | V | 0.009% | 2.17× | 3.68× | 0.999620 | 0.999849 | **0.999970** |
| **Layer 17** | K | 0.060% | 2.02× | 137.20× | 0.999639 | 0.999804 | **0.999943** |
| **Layer 17** | **V** | 0.055% | **18.02×** | **26.87×** | **0.986255** | 0.997945 | **0.999961** |
| Layer 26 | K | 0.137% | 1.38× | 115.28× | 0.999739 | 0.999805 | **0.999939** |
| Layer 26 | V | 0.011% | 1.82× | 2.85× | 0.999788 | 0.999880 | **0.999973** |
| Layer 35 | K | 0.780% | 1.43× | 63.50× | 0.999594 | 0.999688 | **0.999849** |
| Layer 35 | V | 0.025% | 3.26× | 4.43× | 0.999335 | 0.999791 | **0.999972** |

**核心结论**：
1. **为何放弃 Per-tensor / Per-head**：Layer 17 的 V 在 Head 间幅值相差高达 **18.02×**，Per-tensor 余弦相似度暴跌至 **0.986255**；且 Per-head 需要跨所有历史 token 求最大值，无法流式在线更新。
2. **为何选定 Per-token-head 对称 INT8**：每个 `(token, kv_head)` 独立存 1 个 FP16 Scale（额外开销仅 `2 / 128 = 1.56%`），既完全隔绝了 Head 间与 Token 间的离群值干扰（全层余弦相似度 **0.99970 ~ 0.99997**），又天然支持自回归流式写入（每个新 token 独立计算 Scale，无需重算历史 KV）。

### 2.2 单算子与端到端生成精度验证（Qwen3-8B）
* **单算子 Decode PagedAttention 余弦相似度**（`B=4, L=256, Hq=32, Hkv=8, D=128`，对照 PyTorch FP32 Reference）：
  * Triton BF16 PagedAttention：**0.999999**
  * Triton INT8 PagedAttention（SRAM 片上实时反量化）：**0.999958**
* **端到端长短文本 Greedy Decoding 对比**（6 条短文本数学/常识/代码 QA + 1 条 390-token 长文本摘要，每条生成 32 tokens，原始记录见 [qwen3_8b_benchmark_results.json](file:///data/zc/minisglang/reports/qwen3_8b_benchmark_results.json)）：

| 对比配置（vs BF16 Baseline） | 事实/任务准确率 | 32-Token 逐 Token 匹配率 | 完整序列 100% 匹配数 | 说明 |
| :--- | :---: | :---: | :---: | :--- |
| BF16 + Triton + CUDA Graph | **7 / 7 (100%)** | 75.45% | 4 / 7 | 归约顺序与 cuDNN SDPA 不同，开放续写尾部偶发 1 ULP 翻转 |
| **INT8 KV + Triton + CUDA Graph** | **7 / 7 (100%)** | **80.36%** | **5 / 7** | 6 条短 QA 与 390-token 长摘要答案 100% 准确，无精度退化 |

---

## 三、 `torch.profiler` Chrome Trace 对比证据

已通过 [run_qwen3_8b_benchmarks.py](file:///data/zc/minisglang/scripts/run_qwen3_8b_benchmarks.py) 在 `Qwen3-8B`（`batch_size=8`）Decode 阶段连续采集 5 步并导出 Chrome Trace（可直接拖入 [ui.perfetto.dev](https://ui.perfetto.dev/) 查看）：

* **优化前 Trace**：[baseline_qwen3_8b_trace.json](file:///data/zc/minisglang/traces/baseline_qwen3_8b_trace.json)（**66 MB**）
  * Perfetto 中可见每步 Decode 在 36 层 × 8 请求的 Python 循环中产生大量细碎 `aten::index`、`repeat_interleave`、`cudaLaunchKernel` 与隐式 `.item()` CPU-GPU 同步点，GPU 时间线存在明显 **CPU Launch 空泡（Idle Gaps）**。
* **优化后 Trace**：[optimized_int8_cudagraph_qwen3_8b_trace.json](file:///data/zc/minisglang/traces/optimized_int8_cudagraph_qwen3_8b_trace.json)（**11 MB，体积缩小 6×**）
  * Perfetto 中可见每步 Decode 仅剩极轻量的静态缓冲区 `copy_` 与单次 **`cudaGraphLaunch`**，36 层内的 `quant_and_store_kv_kernel`、`paged_attention_decode_kernel` 与 GEMM 在 GPU 端背靠背紧密执行，CPU 下发空泡彻底消除。

---

## 四、 相同显存预算（2.00 GiB KV Budget）分层性能对比表

测试条件：`Qwen/Qwen3-8B` @ RTX 4090，固定 KV Cache 显存预算 **2.00 GiB**，`batch_size = 8`，Prompt ≈ 280 tokens，每请求生成 64 tokens（Kernel 耗时取 `B=16, L=1024` 实测最优值）：

| 配置方案 | KV 显存占用 | 同预算最大 Token 容量 | PagedAttention 单层耗时 | Decode TPOT | Decode 吞吐 | 端到端吞吐 | 相对 Baseline 加速 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **(1) BF16 Baseline** (`TorchSDPA` Eager) | 2.00 GiB | 14,563 tokens (1.00×) | — (Python 循环 + SDPA) | 100.94 ms/tok | 79.3 tok/s | 75.6 tok/s | 1.00× |
| **(2) BF16 + Triton + CUDA Graph** | 2.00 GiB | 14,563 tokens (1.00×) | 80.84 µs (830.1 GB/s) | 22.37 ms/tok | 357.6 tok/s | 287.4 tok/s | **3.80×** (TPOT **4.51×**) |
| **(3) INT8 KV + Triton + CUDA Graph** | 2.00 GiB | **28,679 tokens (1.97×)** | **72.65 µs** (1.11× faster) | **22.11 ms/tok** | **361.9 tok/s** | **290.0 tok/s** | **3.84×** (TPOT **4.57×**) |

**性能归因分析**：
1. **为何 (1) → (2) TPOT 暴降 4.51×（100.94 ms → 22.37 ms）**：`Qwen3-8B` 有 36 层，Eager 模式下 Python 循环 + `TorchSDPA` 逐请求 gather + 隐式 `.item()` 同步导致 CPU 下发延迟远超 GPU 计算时间；切换静态页表 + Triton 算子 + CUDA Graph 后，瓶颈被彻底打回到硬件 HBM 带宽极限（单步读 16.4 GB 权重在 4090 上理论下限 ≈ 16.4 ms，实测 22.11 ms 已接近物理天花板）。
2. **为何 (2) → (3) 在 `B=8, L=340` 时端到端增益温和，但在长上下文/高并发下收益巨大**：在 `B=8, L=340` 时，总 KV 仅 ~0.4 GB，Decode 带宽仍主要由 16.4 GB 权重主导；而在 `B=16, L=1024` 单算子实测中，INT8 已经比 BF16 快 **11.3%**（72.65 µs vs 80.84 µs），且在相同 2.00 GiB KV 预算下可容纳 **1.97×** 的并发 Token，支持更高并发 Batch Size。

---

## 五、 关键超参调优说明（Triton `BLOCK_N` × `num_warps`）

在 `Qwen3-8B` 真实 Attention 形状（`B=16, seq_len=1024, Hq=32, Hkv=8, head_dim=128`）上扫描 9 组 `(BLOCK_N, num_warps)` 配置，实测结果如下：

| `BLOCK_N` | `num_warps` | BF16 耗时 (µs) | BF16 有效带宽 (GB/s) | INT8 耗时 (µs) | INT8 有效带宽 (GB/s) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 32 | 2 | 88.58 | 757.6 | 100.51 | 339.1 |
| 32 | 4 | 102.94 | 651.9 | 112.79 | 302.1 |
| 32 | 8 | 156.77 | 428.1 | 186.98 | 182.3 |
| 64 | 2 | 94.90 | 707.2 | 96.00 | 355.0 |
| **64** | **4** | **80.84** | **830.1** | **72.65** | **469.1** |
| 64 | 8 | 105.11 | 638.4 | 126.13 | 270.2 |
| 128 | 2 | 94.75 | 708.3 | 97.69 | 348.8 |
| 128 | 4 | 122.21 | 549.1 | 98.02 | 347.7 |
| 128 | 8 | 99.79 | 672.5 | 97.10 | 351.0 |

**最终选定配置**：`BLOCK_N = 64, num_warps = 4`
* **为什么 `BLOCK_N=64, num_warps=4` 最优**：
  * `BLOCK_N = 32` 时循环迭代次数翻倍（32 次），Online Softmax 与页表地址计算的指令开销占比升高；`num_warps = 8` 时单 block 线程过多导致寄存器压力上升、SM Occupancy 下降（延迟恶化至 156~187 µs）。
  * `BLOCK_N = 128` 时每个程序块需要常驻 `[128, 128]` 的 K/V Tile，寄存器溢出（register spilling）风险上升。
  * **`BLOCK_N = 64, num_warps = 4`** 在指令级并行度、页表访存合并与 SM Occupancy 之间达到最佳平衡点，BF16 跑出 **830.1 GB/s**（82.4% 硬件带宽利用率），INT8 跑出 **72.65 µs** 最快单层耗时。
