# Phase 2: 深度 Profiling 分析报告（Qwen3-8B @ RTX 4090）

> **采集方法**：使用 `torch.profiler`（`CPU + CUDA` 双维度）在 `Qwen/Qwen3-8B`、`batch_size = 8`、`prompt ≈ 280 tokens` 的 Decode 阶段连续采集 5 步，导出 Chrome Trace 后通过 [analyze_traces.py](../scripts/analyze_traces.py) 对 CUDA Stream 区间求并集，精确计算 GPU Active Time、GPU Idle Gap 与算子耗时分布（**不以 Trace 文件体积推断性能**）。  
> **硬件工具检查**：服务器已安装 `nsys` 与 `ncu`（`/usr/local/cuda/bin/`）；在空闲 GPU 上实测运行 `ncu` 返回 **`ERR_NVGPUCTRPERM`**（普通用户无权访问 NVIDIA 硬件性能计数器）。因此以下严格区分四类指标，绝不将理论推测写成硬件计数器实测：
> 1. **GPU 时间线活跃比例（GPU Timeline Active Ratio）**：本报告实测指标（CUDA Stream 区间并集 / Wall-Clock），反映“GPU 有无 Kernel 在跑”（`19.15% → 83.67%`）。
> 2. **SM 利用率（SM Occupancy / Active Warps）**：**Pending（受限于 `ERR_NVGPUCTRPERM`）**。
> 3. **计算吞吐利用率（Compute / Tensor Core Throughput %）**：**Pending（受限于 `ERR_NVGPUCTRPERM`）**。
> 4. **DRAM 带宽利用率**：区分**有效载荷带宽**（如 `B=16, L=1024` 实测 `830.1 GB/s` = GDDR6X 1008 GB/s 峰值的 82.4%）与**实际 DRAM 事务吞吐**（含页表读取与 L2 Miss，**Pending `ERR_NVGPUCTRPERM`**）。

### 关于“无 Profiler TPOT (`100.94 ms`) < Profiling Idle Gap (`124.91 ms`)”的定量解释
在 Baseline 中，无 Profiler 实测 TPOT 为 **`100.94 ms/step`**，而开启 `torch.profiler` 后的 5 步均值 Wall-Clock 拉长至 **`154.50 ms/step`**（GPU Busy `29.59 ms` + Idle Gap `124.91 ms`）：
* **根因是 Eager 模式的 CPU Profiler 追踪扰动**：Baseline 单步发射 `4,045` 次 `cudaLaunchKernel`、`576` 次 `aten::item`、`576` 次 `aten::index`、`576` 次 `repeat_interleave`、`1,269` 次 `copy_` 等上万条 CPU 事件，Profiler 为每条事件记录时间戳引入了约 **`53.56 ms/step`** 的纯 CPU 追踪开销，且这部分开销全部落入 GPU Idle Gap。
* **扣除扰动后的真实 Idle Gap**：即便从 `100.94 ms` 中扣除 `29.59 ms` GPU Busy，无 Profiler 下的真实 GPU Idle Gap 仍高达 **`~71.35 ms/step`（~70.7%）**。
* 相比之下，开启 CUDA Graph 后单步仅记录 ~12 条 CPU 事件，Profiler 扰动暴降至 **`25.60 - 22.11 = 3.49 ms/step`**。

![Qwen3-8B Decode Step Profiling Breakdown](assets/profiling_breakdown.png)

---

## 一、 优化前后全局指标对比（5 步 Decode 均值，Qwen3-8B, B=8）

| 维度 | 优化前：BF16 Baseline (`TorchSDPA` Eager) | 优化后：Static PageTable + INT8 + Triton + CUDA Graph | 变化倍数 |
| :--- | :---: | :---: | :---: |
| **Profiler 下单步 Wall-Clock** | 154.50 ms | 25.60 ms | **6.04×** |
| **无 Profiler 实测 TPOT** | 100.94 ms | 22.11 ms | **4.57×** |
| **单步 GPU 真实计算时间（并集）** | 29.59 ms | 21.42 ms | 1.38× |
| **单步 GPU Idle Gap（空泡）** | **124.91 ms (80.85%)** | **4.18 ms (16.33%)** | **空泡减少 29.9×** |
| **GPU 时间线利用率** | **19.15%** | **83.67%** | **+64.52 pp (4.37×)** |
| **`cudaLaunchKernel` 次数 / 步** | **4,045 次** | **4 次** (+ 1 次 `cudaGraphLaunch`) | **减少 1,011×** |
| **`cudaStreamSynchronize` / 步** | **581 次** | **5 次** | **减少 116×** |
| **`aten::item` 隐式同步 / 步** | **576 次** | **0 次** | **彻底消除** |
| **`aten::repeat_interleave` / 步** | **576 次** | **0 次** | **彻底消除** |
| **`aten::index` KV Gather / 步** | **576 次** | **0 次** | **彻底消除** |

---

## 二、 逐项瓶颈根因剖析（证据 → 代码位置 → 优化 → 瓶颈转移）

### 瓶颈 1：Python 循环内 `.item()` 引发的 CPU-GPU 隐式同步风暴
1. **Trace 证据**：Baseline 单步触发 **576 次 `aten::item` / `aten::_local_scalar_dense`** 与 **581 次 `cudaStreamSynchronize`**，仅同步等待与 CPU 调度即造成 **124.91 ms/step（占总时长 80.85%）** 的 GPU 空泡。
2. **源码位置**：[minisgl/attention/base.py](../minisgl/attention/base.py) `TorchSDPABackend.forward_decode()`：
   - 36 层 × 8 个请求 × 2 次 `.item()`（读取 `seq_len` 和 `req_pool_idx`）= 恰好 **576 次/步**。
3. **产生原因**：PyTorch 中对 GPU Tensor 调用 `.item()` 会强制同步当前 CUDA Stream，把单个标量通过 PCIe D2H 拷回 CPU，彻底打断 CPU 异步发射流水线。
4. **优化措施**：引入固定地址 `StaticPageTable`（[minisgl/memory/page_table.py](../minisgl/memory/page_table.py)）与 Triton `paged_attention_decode_kernel`，让 GPU 线程直接在片内读取 `req_pool_indices` 和 `seq_lens` 指针，Host 侧零 `.item()`。
5. **同口径对比**：`aten::item` 从 **576 次/步 → 0 次/步**，`cudaStreamSynchronize` 从 **581 次 → 5 次**。

### 瓶颈 2：36 层 × Batch 逐请求 `repeat_interleave` + `aten::index` + `SDPA` 发射风暴
1. **Trace 证据**：Baseline 单步执行 **4,045 次 `cudaLaunchKernel`**（仅 CUDA Driver 发射开销占 **21.91 ms/step**），其中 `aten::repeat_interleave` 576 次/步（17.42 ms CPU 调度）、`aten::index` 576 次/步（11.47 ms）、`aten::scaled_dot_product_attention` 288 次/步（21.45 ms），`Memcpy/Memset` 583 次/步（1.175 ms GPU 耗时）。
2. **源码位置**：[minisgl/attention/base.py](../minisgl/attention/base.py)（逐请求 `k_buf[slots]` gather + `repeat_interleave(4, dim=1)` + `contiguous()` + `F.scaled_dot_product_attention`）。
3. **产生原因**：
   - GQA（32 Q Heads / 8 KV Heads）在 `TorchSDPABackend` 中显式把 K/V 复制 4 份写入新显存再算 SDPA，既放大 4× KV 读写又产生额外小 Kernel。
   - 逐请求 Python 循环把原本 1 次 Batched Attention 拆成了 `batch_size` 次小算子发射。
4. **优化措施**：编写单次发射的 Triton `paged_attention_decode_kernel`（[minisgl/kernels/paged_attention.py](../minisgl/kernels/paged_attention.py)），Grid 为 `(batch_size, num_q_heads)`，通过 `kv_head = q_head // GQA_GROUP` 原生支持 GQA，零 `repeat_interleave`、零中间张量分配；配合分档 `CudaGraphRunner`（[minisgl/engine/cuda_graph_runner.py](../minisgl/engine/cuda_graph_runner.py)）将 36 层所有 Kernel 打包为单次 `cudaGraphLaunch`。
5. **同口径对比**：`cudaLaunchKernel` 从 **4,045 次/步 → 4 次/步 + 1 次 `cudaGraphLaunch`**；Attention 36 层总 GPU 耗时收敛至 **0.948 ms/step**（仅 **26.3 µs/层**）。

### 瓶颈 3：优化后瓶颈转移分析（GPU Busy = 21.42 ms/step 拆解）

| GPU Kernel 类别 | 单步 GPU 耗时 (ms) | 占 GPU Busy 比例 | 占总 Wall-Clock 比例 | Kernel 次数 / 步 |
| :--- | :---: | :---: | :---: | :---: |
| **GEMM / Linear**（QKV/O/MLP/LM Head） | **17.782 ms** | **83.0%** | **69.5%** | 325 |
| **Norm / RoPE / Elementwise** | **2.631 ms** | **12.3%** | **10.3%** | 1,919 |
| **Attention**（Triton INT8 PagedAttention） | **0.948 ms** | **4.4%** | **3.7%** | 36 |
| **KV Quant & Store**（Triton 融合量化写入） | **0.053 ms** | **0.25%** | **0.21%** | 37 |
| **Memcpy / Memset** | 0.014 ms | 0.07% | 0.05% | 12.8 |
| **Sampling**（`argmax`） | 0.007 ms | 0.03% | 0.03% | 1 |
| **GPU Idle Gap（CPU 调度与同步）** | **4.18 ms** | — | **16.3%** | — |

**瓶颈转移结论**：
1. **第一瓶颈已完全转移至 BF16 权重访存（GEMM/GEMV，83.0% GPU 时间）**：`Qwen3-8B` BF16 权重约 16.4 GB，在 RTX 4090（1008 GB/s GDDR6X）上单步读完权重的理论物理下界约为 `16.4 / 1008 ≈ 16.3 ms`，实测 GEMM 耗时 **17.78 ms**，已达 **~92% 硬件访存效率**；进一步压低短上下文 TPOT 必须依赖 **权重定量化（W4A16/FP8）** 或 **投机解码（Speculative Decoding）**。
2. **第二瓶颈是细碎 Elementwise 算子（12.3% GPU 时间，1,919 次/步）**：`RMSNorm`、`RoPE`、`QK-Norm`、`SwiGLU` 仍由 PyTorch 拆成多个独立 Kernel，存在多次中间激活读写；融合为 `fused_rmsnorm_residual` 与 `fused_qk_norm_rope` 可直接压缩这 2.63 ms。
3. **第三瓶颈是采样同步（残余 4.18 ms Idle Gap）**：`Sampler.forward()` 末尾的 `logits.argmax(dim=-1).tolist()` 触发阻塞式 `cudaMemcpyAsync`（Trace 中 CPU 等待 21.39 ms），使 CPU 无法提前准备下一轮 `Scheduler.get_next_batch()`；采用 SGLang 式的 **Zero-Overhead Async Scheduling（CPU 提前 1 步异步调度）** 可掩盖剩余的 CPU 调度间隙。

---

## 三、 Prefill 阶段特征说明
在 `B=8, prompt ≈ 280 tokens` 下（总计 ~2,240 tokens），Prefill 单步耗时从 Baseline 的 **414.69 ms** 降至优化后的 **372.86 ms**（提升 1.11×）：
* Prefill 属于 **Compute-bound**（大量 GEMM 跑在 Tensor Core 上），因此静态页表与 Triton 融合写入带来的 42 ms 收益主要来自消除 36 层内的 `aten::index` KV 写入开销与无前缀命中时直接复用新鲜 BF16 `q, k, v` 走 cuDNN FlashAttention（避免额外读取 KV 缓冲）。
* 当 `RadixCache` 命中历史前缀（`prefix_len > 0`）时，`TritonAttentionBackend.forward_prefill` 切换到 `paged_attention_prefill_kernel` 在片上反量化历史 INT8 前缀，跳过已缓存前缀的 QKV 投影与 MLP 计算。

---

## 四、 复现命令
```bash
# 重新解析本地 Chrome Trace 并生成图表与 JSON
python3 scripts/analyze_traces.py
```
原始数据保存在 [reports/profiling_analysis.json](../reports/profiling_analysis.json)。
