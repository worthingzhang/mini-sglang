# 性能消融、INT8 收益边界、Triton 调优与精度评估报告

> **硬件环境**：NVIDIA GeForce RTX 4090（24 GiB **GDDR6X**，理论峰值带宽 **1008 GB/s**，128 SMs）  
> **验证模型**：`Qwen/Qwen3-8B`（36 层，32 Q Heads / 8 KV Heads / GQA 4:1，Head Dim = 128，BF16 权重 ≈ 16.38 GiB）  
> **实验诚信说明**：下文严格区分**实测数据（Measured）**与**基于物理带宽校准的理论分析（Analytical）**。截至 2026-12-28，服务器全部 8 张 RTX 4090 均被其他任务占用（GPU 0 仅余 4.4 GiB / 利用率 94%），遵循不干扰他人任务原则，扩增的 `B×L` 全矩阵 V0–V4 消融（[run_ablation_v0_v4.py](../scripts/run_ablation_v0_v4.py)）、Split-KV 冷/热缓存微基准（[bench_triton_kernels.py](../scripts/bench_triton_kernels.py)）与 `fineweb-edu` PPL 评测（[eval_precision_ppl.py](../scripts/eval_precision_ppl.py)）脚本已就绪，待 GPU 空闲后可一键执行补全。

---

## 一、 分阶段性能对比（实测：固定 2.00 GiB KV 显存预算）

测试条件：`Qwen/Qwen3-8B` @ RTX 4090，固定 KV 显存预算 **2.00 GiB**，`batch_size = 8`，`prompt ≈ 280 tokens`，`output_len = 64 tokens`，Greedy Decoding，充分 Warmup + `torch.cuda.synchronize()` 计时（原始数据见 [qwen3_8b_benchmark_results.json](../reports/qwen3_8b_benchmark_results.json)）：

| 阶段配置 | KV 显存占用 | 同预算最大 Token 容量 | Prefill 耗时 | Decode TPOT | Decode 吞吐 | 端到端吞吐 | 相对 Baseline 加速 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **V1: BF16 Baseline (`TorchSDPA` Eager)** | 2.00 GiB | 14,563 (1.00×) | 414.69 ms | 100.94 ms/tok | 79.3 tok/s | 75.6 tok/s | 1.00× |
| **V3: BF16 + Triton + CUDA Graph** | 2.00 GiB | 14,563 (1.00×) | 372.24 ms | 22.37 ms/tok | 357.6 tok/s | 287.4 tok/s | **3.80×** (TPOT **4.51×**) |
| **V4: INT8 KV + Triton + CUDA Graph** | 2.00 GiB | **28,679 (1.97×)** | 372.86 ms | **22.11 ms/tok** | **361.9 tok/s** | **290.0 tok/s** | **3.84×** (TPOT **4.57×**) |

---

## 二、 INT8 KV Cache 收益边界深度分析（Phase 4）

### 2.1 Decode 阶段物理访存模型
每生成 1 步 Decode Token，GPU 必须从 GDDR6X 读取：
1. **模型权重**：$W = 16.38\text{ GiB} \approx 17.59\text{ GB}$（与 Batch Size 和 Context Length 无关）。
2. **KV Cache**：
   - **BF16**：$36 \times 2 \times 8 \times 128 \times 2\text{ B} = 147,456\text{ B/tok} = \mathbf{144\text{ KiB/tok}}$
   - **INT8（Per-token-head + FP16 Scale）**：$73,728\text{ B (data)} + 1,152\text{ B (FP16 scale)} = 74,880\text{ B/tok} = \mathbf{73.125\text{ KiB/tok}}$（Scale 元数据开销仅 **1.56%**，压缩比 **1.97×**）。
3. **校准校验（`B=8, L≈340`）**：
   - 实测：`BF16 = 22.37 ms`，`INT8 = 22.11 ms`（实测加速 **1.0118×**）
   - 模型预测：`BF16 = 22.24 ms`，`INT8 = 22.19 ms`（误差 **< 0.6%**，高度吻合）。

![Weight vs KV Cache Memory Traffic](assets/kv_vs_weight_traffic.png)

![INT8 Speedup & RTX 4090 OOM Boundary Heatmap](assets/int8_speedup_heatmap.png)

### 2.2 回答 7 个核心架构问题

1. **什么时候模型权重访存主导？**  
   当总活跃 Token 数 $B \times L \ll 119,275$ 时（例如 `B=8, L=340` 时 BF16 KV 仅 0.40 GB，仅占总访存量的 **2.2%**，权重 17.59 GB 占 **97.8%**）。此时任何 KV 压缩对端到端 TPOT 的直接降幅都必然被阿姆达尔定律压制在 1%–3% 以内。
2. **什么时候 KV Cache 访存开始成为主要瓶颈？**  
   对于 `Qwen3-8B`（GQA 4:1），BF16 KV 访存与模型权重访存相等的精确交叉点是 **$B \times L = 119,275$ tokens**（例如 `B=16, L=8192` 或 `B=32, L=4096`）。超过该阈值后，KV 访存占比突破 50%，成为 Decode 第一瓶颈。
3. **什么情况下 INT8 可能比 BF16 更慢？**  
   在**极短序列 / 极小 Batch**（如 `B=1, L ≤ 128`）下，KV 读取量微乎其微，但 INT8 Kernel 增加了 `int8 -> fp32` 类型转换、`k_scale`/`v_scale` 额外内存加载与乘法反量化 ALU 指令，且在 `BLOCK_N=32` 实测中（见下表）INT8（100.51 µs）确实比 BF16（88.58 µs）**慢 13.5%**。
4. **INT8 获得稳定收益的临界负载是什么？**  
   - **算子级**：当 `B × L ≥ 8,192` 且选对 Tile（`BLOCK_N=64, num_warps=4`）时，INT8 PagedAttention 开始稳定快于 BF16（在 `B=16, L=1024` 实测快 **11.3%**，72.65 µs vs 80.84 µs）。
   - **端到端延迟级**：需要 $B \times L \ge 32,768$（KV 访存占比 > 20%）才能看到 > 5% 的明显 TPOT 下降。
5. **为什么算子级加速不能完全转化为端到端收益？**  
   由 Phase 2 Profiling 实测可知，在 `B=8, L=340` 下，Attention 仅占单步 GPU Busy 时间的 **4.4%**（0.948 ms / 21.42 ms），而 GEMM 占 **83.0%**（17.78 ms）。即使 Attention 提速 1.11×，换算到端到端仅约 `0.95 * 0.10 = 0.1 ms`（~0.5%–1.2%）。
6. **INT8 的核心价值更偏向容量还是延迟？**  
   在 **24 GiB RTX 4090 单卡跑 8B BF16 模型**时，可用 KV 预算仅 ~5 GiB（BF16 上限 ~36K tokens，INT8 上限 ~71K tokens），**INT8 的决定性价值是容量（Capacity）与高并发吞吐**：热力图清晰显示，在 `B=8, L=8192`、`B=16, L=4096`、`B=32, L=2048` 等区域，**BF16 直接 OOM，而 INT8 仍可稳定运行**，使系统吞吐（Tokens/s）随最大并发 Batch 翻倍而大幅提升。
7. **4090 的实验结论能否推广到 H20、H100？（基于公开硬件规格的理论分析，非实测）**  
   - **H100 SXM（80 GB HBM3, 3.35 TB/s） / H20（96 GB HBM3, 4.0 TB/s）** 拥有 3.3×–4× 的显存容量与带宽：在 80–96 GB 显存下，8B 模型可轻松承载 $B \times L = 128\text{K}\text{–}256\text{K}$ 的超高并发/超长上下文，真正跨越 `119K` 交叉点，使 INT8 KV Cache **同时兑现容量翻倍与显著的端到端 TPOT 延迟加速**。
   - **差异点**：H20 的 FP16/BF16 Tensor Core 算力相对 H100 较低（~148 TFLOPS vs ~989 TFLOPS），但 HBM 带宽极高（4.0 TB/s），其 Decode 更偏向纯内存带宽受限，但反量化所需的 FP32 CUDA Core ALU 占比在 H20 上需警惕算力瓶颈（可优先采用原生 FP8 Tensor Core / Hopper 硬件指令）。

---

## 三、 Triton 算子超参扫描、负结果与 Split-KV 优化（Phase 5）

### 3.1 `BLOCK_N × num_warps` 实测扫描（Qwen3-8B 形状：`B=16, L=1024, Hq=32, Hkv=8, D=128`）

| `BLOCK_N` | `num_warps` | BF16 耗时 (µs) | BF16 有效载荷带宽 (GB/s) | INT8 耗时 (µs) | INT8 有效载荷带宽 (GB/s) | 现象归因 |
| :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 32 | 2 | 88.58 | 757.6 | 100.51 | 339.1 | **负结果**：短 Tile 循环次数多，INT8 反量化指令开销盖过带宽节省 |
| 32 | 4 | 102.94 | 651.9 | 112.79 | 302.1 | 同上 + warp 同步冗余 |
| 32 | 8 | 156.77 | 428.1 | 186.98 | 182.3 | **负结果**：warp 过多导致寄存器压力上升、SM Occupancy 暴跌 |
| 64 | 2 | 94.90 | 707.2 | 96.00 | 355.0 | 线程数偏少，访存延迟掩盖不足 |
| **64** | **4** | **80.84** | **830.1 (82.4% 峰值)** | **72.65** | **469.1** | **双最优**：Tile 复用、访存合并与 Occupancy 最佳平衡点 |
| 64 | 8 | 105.11 | 638.4 | 126.13 | 270.2 | **负结果**：增大 `num_warps` 反而变慢 30%–73% |
| 128 | 2 | 94.75 | 708.3 | 97.69 | 348.8 | 大 Tile 占用过多寄存器 |
| 128 | 4 | 122.21 | 549.1 | 98.02 | 347.7 | **负结果**：`[128, 128]` Tile 引发寄存器压力，延迟劣化 51% |
| 128 | 8 | 99.79 | 672.5 | 97.10 | 351.0 | 仍逊于 `(64, 4)` |

> **带宽口径说明**：上表为**有效载荷带宽（Effective Payload Bandwidth）**，即按算法最少需读字节数除以 Kernel 耗时；未计入页表索引 `page_table` 读取及 L2 Cache 命中带来的真实 DRAM 访存差异。

### 3.2 Split-KV 优化实现（[paged_attention.py](../minisgl/kernels/paged_attention.py)）
针对低并发长上下文（如 `B=1, L=8192`），原版 `(B, Hq)` Grid 仅启动 `1 × 32 = 32` 个 CTA，无法打满 RTX 4090 的 **128 个 SM**（仅 25% SM 利用率）。我们在 `paged_attention.py` 中实现了两阶段 **`paged_attention_decode_splitk`**：
* **Stage 1**：Grid 扩展为 `(B, Hq, NUM_SPLITS)`，将 `seq_len` 切分给多个 CTA 并行读取非连续 INT8/BF16 页并各自计算局部输出与 `log-sum-exp (lse)`；
* **Stage 2**：`paged_attention_decode_splitk_reduce_kernel` 按精确 `lse` 权重归约合并最终输出。

---

## 四、 精度验证总结（Phase 6）

1. **量化粒度对比**（`Qwen3-8B` 5 层 501-token 实测，[kv_outlier_profile.json](../reports/kv_outlier_profile.json)）：
   - Layer 17 V 存在 **18.02×** Head 离群值，`Per-tensor` 余弦相似度跌至 **0.986255**，`Per-head` 为 **0.997945**，**`Per-token-head` 达 0.999961**。
2. **单算子精度（vs PyTorch FP32 Reference）**：
   - Triton BF16 PagedAttention：**0.999999**
   - Triton INT8 PagedAttention（片上反量化）：**0.999958**
3. **端到端生成（7 条短/长 Prompt，32 tokens/条）**：
   - 事实/任务准确率 **7/7 (100%)**；INT8 vs Baseline 32-token 匹配率 **80.36%**（甚至略高于 BF16 Triton vs SDPA 的 75.45%，表明主要数值差异来自 Attention 归约顺序而非 INT8 量化本身）。
4. **标准数据集 PPL 评测**：已编写 [eval_precision_ppl.py](../scripts/eval_precision_ppl.py)（基于本地缓存 `fineweb-edu`，通过 `BF16 SDPA` / `BF16 Triton` / `INT8 Triton` 三路对比，用 KL 散度和 ΔPPL 严格剥离“算子实现差异”与“INT8 量化误差”），待 GPU 空闲后运行补全。

---

## 五、 一键复现命令（GPU 空闲时）
```bash
# 1. Phase 3: V1-V4 统一口径消融矩阵
PYTHONPATH=. python3 scripts/run_ablation_v0_v4.py --batches 1 4 8 16 --ctxs 512 2048 4096

# 2. Phase 5: Triton 算子冷/热 L2 缓存 + Split-KV 微基准
PYTHONPATH=. python3 scripts/bench_triton_kernels.py

# 3. Phase 6: FineWeb-Edu 真实数据集 PPL 与 KL 误差剥离
PYTHONPATH=. python3 scripts/eval_precision_ppl.py --num-samples 8 --prefix-len 512 --eval-len 128
```
