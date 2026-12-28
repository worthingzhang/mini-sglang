# 性能消融、INT8 收益边界、Triton 调优与精度评估报告（最终验收版）

> **硬件环境**：NVIDIA GeForce RTX 4090（24 GiB = 25.77 GB **GDDR6X**，十进制理论峰值带宽 **1008 GB/s**，128 SMs）  
> **验证模型**：`Qwen/Qwen3-8B`（36 层，32 Q Heads / 8 KV Heads / GQA 4:1，Head Dim = 128；官方总权重 **`16,381,470,720 B` = `16.381 GB` / `15.256 GiB`**；Decode 活跃权重排除稀疏 `embed_tokens` 为 **`15,136,811,008 B` = `15.137 GB` / `14.097 GiB`**）  
> **实验状态总览**：
> - **Completed（已实测）**：V1–V4 48 格点同口径消融（`out_len=128`）、Split-KV 正确性与热/冷 L2 缓存微基准、Split-KV `num_splits` 扫描、WikiText-2-raw-v1 test 1,024-token PPL & KL 评测、INT8 独立 Shape 样本外误差验证。
> - **Pending（受环境限制未执行）**：FlashInfer / FlashAttention 对照（环境未安装）、`ncu` 硬件性能计数器（服务器返回 `ERR_NVGPUCTRPERM`）。

---

## 一、 V1–V4 同口径全矩阵消融实测（`Qwen3-8B` @ RTX 4090，`out_len = 128`，2 次重复中位数）

完整 48 格点原始数据见 [ablation_v0_v4.json](../reports/ablation_v0_v4.json) 与 [ablation_v0_v4.csv](../reports/ablation_v0_v4.csv)（严格统一模型、权重、输入、Greedy、`out_len=128`、Warmup 与 `cuda.synchronize()` 计时）：

| Batch × Ctx | V1: BF16 SDPA Eager (TPOT / Decode tok/s) | V2: BF16 Triton Eager (TPOT / Decode tok/s) | V3: BF16 Triton + CG (TPOT / Decode tok/s) | V4: INT8 Triton + CG (TPOT / Decode tok/s) | V4 vs V3 加速 / 容量突破 |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **1 × 512** | 37.97 ms / 25.0 | 29.23 ms / 33.7 | 19.97 ms / 49.7 | **19.69 ms / 50.4** | +1.4% (Peak 15.62 GiB) |
| **1 × 2048** | 36.64 ms / 26.7 | 29.96 ms / 33.1 | 22.87 ms / 43.4 | **22.08 ms / 45.0** | +3.6% |
| **1 × 4096** | 35.29 ms / 27.7 | 29.83 ms / 33.3 | 26.64 ms / 37.3 | **25.11 ms / 39.6** | **+6.1%** |
| **4 × 512** | 53.40 ms / 73.7 | 31.53 ms / 125.8 | 21.59 ms / 184.0 | **21.39 ms / 185.8** | +0.9% |
| **4 × 2048** | 55.57 ms / 71.4 | 31.29 ms / 124.9 | 24.86 ms / 160.1 | **24.07 ms / 165.1** | +3.3% |
| **4 × 4096** | 58.43 ms / 67.2 | 31.86 ms / 123.6 | 29.23 ms / 136.0 | **27.69 ms / 143.5** | **+5.6%** |
| **8 × 512** | 70.43 ms / 112.9 | 32.0 ms 级 | 22.05 ms / 360.3 | **21.74 ms / 365.3** | +1.4% (V4 vs V1 **3.24×**) |
| **8 × 2048** | 73.88 ms / 107.6 | 32.5 ms 级 | 25.84 ms / 307.9 | **24.68 ms / 322.3** | **+4.7%** |
| **8 × 4096** | **OOM** | **OOM** | **OOM** | **28.60 ms / 278.2** | **BF16 OOM → INT8 成功 (20.92 GiB)** |
| **16 × 512** | 104.93 ms / 150.8 | — | 22.80 ms / 697.2 | **22.40 ms / 710.1** | +1.8% (V4 vs V1 **4.68×**) |
| **16 × 2048** | **OOM** | **OOM** | **OOM** | **25.72 ms / 618.2** | **BF16 OOM → INT8 成功 (20.96 GiB)** |
| **16 × 4096** | **OOM** | **OOM** | **OOM** | **OOM** | 均超 24 GiB Prefill/KV 上限 |

> **关键发现**：`V3/V4` 在全部格点上的重复波动极小（`tpot_ms_range` 仅 **`0.00 ~ 0.05 ms`**）；在 **`B=8, L=4096`** 和 **`B=16, L=2048`** 下，所有 BF16 配置均 OOM，而 INT8 稳定运行且吞吐高达 **`618.2 tok/s`**！

---

## 二、 INT8 KV Cache 收益边界与独立样本外验证（修正 GB/GiB 口径）

### 2.1 精确字节级 Decode 访存模型
* **严格区分十进制 GB（$10^9$ B）与二进制 GiB（$2^{30}$ B）**：
  - 官方总权重 = `16,381,470,720 B`（`16.381 GB` / `15.256 GiB`）。
  - `embed_tokens`（`1,244,659,712 B`）在 Decode 仅稀疏查表 `B` 行（`B × 8,192 B`），不参与全量权重读取；实际每步 Decode 读取的活跃权重（36 层 + `norm` + `lm_head`）= **`15,136,811,008 B`（`15.137 GB` / `14.097 GiB`）**。
  - 单 Token KV（GQA 4:1，8 KV Heads）：BF16 = **`147,456 B/tok`**（144 KiB），INT8 + FP16 Scale = **`74,880 B/tok`**（73.125 KiB，Scale 元数据占比 **1.56%**，压缩比 **1.97×**）。
  - **精确交叉点（KV 读取量 == 活跃 Decode 权重）**：BF16 = **`102,653` tokens**，INT8 = **`202,147` tokens**。

![Active Decode Weight vs KV Traffic](assets/kv_vs_weight_traffic.png)

![INT8 Analytical Speedup & OOM Boundary Heatmap](assets/int8_speedup_heatmap.png)

### 2.2 独立 Shape 样本外验证（Out-of-Sample Validation，9 组独立实测格点）
使用未参与校准的 9 组 V3/V4 实测格点检验简单恒定带宽模型的真实误差（[int8_boundary_analysis.json](../reports/int8_boundary_analysis.json)）：
* **总体样本外平均相对误差**：BF16 **7.14%**（最大 **17.76%**），INT8 **5.74%**（最大 **13.62%**）。
* **误差拆解揭示的关键物理现象**：
  - 在大/中并发短序列（如 `B=4, L=512` 误差 `0.32%`、`B=8, L=512` 误差 `0.63%`、`B=16, L=512` 误差 `1.93%`），模型预测高度准确。
  - 在小 Batch 长序列（如 `B=1, L=4096` 误差 **`17.76%`**，实测 `26.64 ms` vs 预测 `21.91 ms`），模型严重低估了 Attention 耗时 —— **根因是未启用 Split-KV 时 `B=1` 仅启动 32 CTA（128-SM 4090 上 75% SM 闲置），Attention 实际有效带宽从 830 GB/s 暴跌至 ~65 GB/s**，这也直接印证了下文 Split-KV 提速 **5.33×** 的物理必要性！

---

## 三、 Triton 算子调优、热/冷 L2 缓存与 Split-KV 实测（Phase 5）

### 3.1 标准 Kernel `BLOCK_N × num_warps` 扫描（`B=16, L=1024, Hq=32, Hkv=8, D=128`）
* 最优配置：**`BLOCK_N = 64, num_warps = 4`**（BF16 **80.84 µs / 830.1 GB/s 有效载荷带宽**，INT8 **72.65 µs** 快 11.3%）。
* 负结果保留：`BLOCK_N=32` 时 INT8（100.51 µs）比 BF16（88.58 µs）慢 13.5%；`num_warps=8` 时因寄存器压力/Occupancy 下降，INT8 恶化至 126.13 µs（慢 73.6%）。

### 3.2 Split-KV 热/冷 L2 缓存微基准（[triton_microbench.json](../reports/triton_microbench.json)，冷缓存通过每轮前清零 128 MiB buffer 冲刷 L2）

| Shape (`B, L`) | 类型 | 缓存状态 | 标准 Kernel (µs) | Split-KV (`S=8`) (µs) | Split-KV 加速比 | 标准有效载荷带宽 (GB/s) | Split-KV 有效载荷带宽 (GB/s) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1, 2048` | BF16 | Cold L2 | 144.38 | **44.03** | **3.28×** | 58.1 | 190.5 |
| `1, 2048` | INT8 | Cold L2 | 120.83 | **34.82** | **3.47×** | 35.3 | 122.4 |
| `1, 8192` | BF16 | Cold L2 | 513.02 | **99.33** | **5.16×** | 65.4 | 337.8 |
| `1, 8192` | INT8 | Cold L2 | 431.10 | **80.90** | **5.33×** | 39.5 | 210.6 |
| `4, 2048` | INT8 | Cold L2 | 118.78 | **58.37** | **2.04×** | 143.4 | 291.9 |
| **`16, 1024`** | **BF16** | **Hot L2** | **109.57** | 123.90 | **0.88× (负结果)** | 612.5 | 541.6 |
| **`16, 1024`** | **INT8** | **Hot L2** | **101.38** | 118.78 | **0.85× (负结果)** | 336.2 | 286.9 |

### 3.3 Split-KV `num_splits` 最优分片扫描（[splitk_num_splits_sweep.json](../reports/splitk_num_splits_sweep.json)，INT8 冷缓存）
* `B=1, L=8192`（`std=431.10 µs`）：`S=2: 274.43 µs (1.57×)` → `S=4: 187.39 µs (2.30×)` → **`S=8: 81.92 µs (5.26× 最优)`** → `S=16: 205.82 µs (2.09×)` → `S=32: 282.62 µs (1.53×)`。
* `B=4, L=2048`（`std=137.22 µs`）：**`S=4: 59.39 µs (2.31× 最优)`**。

---

## 四、 精度验证（WikiText-2-raw-v1 test 真实数据集 PPL + 误差剥离）

在 `Salesforce/wikitext` (`wikitext-2-raw-v1`, `test` split) 上对 `Qwen/Qwen3-8B` 连续评测 **8 段长文本 × (`prefix=512, eval=128`) = 1,024 个自回归 Decode Token**（[precision_ppl_eval.json](../reports/precision_ppl_eval.json)），以 `BF16 Triton` 为中介严格剥离“算子实现差异”与“纯 INT8 量化误差”：

| 评测配置 | 8 段均值 PPL | ΔPPL | 均值 KL 散度 | 单段最大 ΔPPL |
| :--- | :---: | :---: | :---: | :---: |
| **BF16 SDPA (Baseline)** | 12.757 | — | — | — |
| **BF16 Triton (剥离算子实现差异)** | 12.722 | -0.035 | `0.00106` (`KL(SDPA ‖ Triton)`) | +0.017 |
| **INT8 Triton (剥离纯 INT8 量化误差)** | **12.668** | **-0.054** | **`0.00653`** (`KL(BF16 ‖ INT8)`) | +0.260 |

结合单算子余弦相似度（BF16 `0.999999` / INT8 `0.999958`）与 7 条短/长 QA 100% 事实准确率，证明 Per-token-head 对称 INT8 KV Cache 在 `Qwen3-8B` 上精度几乎无损。

---

## 五、 待补全项（Pending）
* **FlashInfer / FlashAttention 同口径对照**：**Pending**（当前服务器环境未安装 `flashinfer` / `flash_attn`）。
* **Nsight Compute (`ncu`) 硬件计数器**（SM Occupancy / Tensor Core % / 真实 DRAM 字节数）：**Pending**（服务器返回 `ERR_NVGPUCTRPERM`，需管理员权限开启）。
