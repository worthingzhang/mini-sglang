# Mini-SGLang 面试核心证据手册（Interview Evidence Pack）

> **编写原则**：严格区分 **【实际工程经历】**（可由 Git Commit、单元测试、Trace 或实测 JSON 佐证）、**【事后定量分析】**（基于实测数据建立的物理模型或归因）与 **【理论推测 / 未验证项】**（受限于硬件或环境尚未实测的结论）。绝不编造任何个人经历或硬件计数器数值。

---

## 案例 1：CPU Launch Overhead 与分档 CUDA Graph 优化

### 1. 真实问题及复现方式
* **【实际工程经历】**：在 `Qwen/Qwen3-8B`（`B=8, prompt≈280, gen=64`）上运行 `TorchSDPABackend`（Eager）时，无 Profiler 实测 Decode TPOT 高达 **`100.94 ms/tok`**（`V1` 在 `B=16, L=512` 更达 `104.93 ms/tok`），远高于 RTX 4090 读取 `15.14 GB` 活跃 Decode 权重的理论下界（`~15.0 ms`）。
* **复现命令**：
  ```bash
  PYTHONPATH=. python3 scripts/run_qwen3_8b_benchmarks.py
  python3 scripts/analyze_traces.py
  ```

### 2. 关键源码位置
* 同步与循环根因：[minisgl/attention/base.py](../minisgl/attention/base.py)（`TorchSDPABackend.forward_decode` 内 36 层 × Batch 逐请求 `.item()`、`k_buf[slots]` gather、`repeat_interleave`）
* 零同步静态显存地基：[minisgl/memory/kv_cache.py](../minisgl/memory/kv_cache.py)（GPU 常驻 `int32` 空闲栈）与 [minisgl/memory/page_table.py](../minisgl/memory/page_table.py)（固定地址 `StaticPageTable [max_reqs+1, max_seq_len]`）
* 分档 Graph 实现：[minisgl/engine/cuda_graph_runner.py](../minisgl/engine/cuda_graph_runner.py)（`capture()` 逆序共享 `_graph_pool`、`replay()` 原地 `copy_` + `dummy_row`/`dummy_slot=0` 补齐）

### 3. 原理与数学模型
* 设单步总耗时 $T_{\text{step}} = T_{\text{gpu\_busy}} + T_{\text{idle\_gap}}$。
* Eager 模式下，CPU 每次 `cudaLaunchKernel` 耗时约 $5\text{–}10\,\mu\text{s}$，每次 `.item()` 触发 `cudaStreamSynchronize` 强制排空流水线。当单层小算子 GPU 执行时间小于 CPU 发射+同步时间时，GPU 时间线出现大量 Idle Gap。
* CUDA Graph 将 36 层数百个算子的拓扑与固定虚拟地址一次性录制，重放时 Host 侧退化为单次 `cudaGraphLaunch`，大幅削减 CPU Launch 延迟。

### 4. 排查过程和证据
* **【实际工程经历】**：使用 `torch.profiler` 采集 `Qwen3-8B`（`B=8`）连续 5 步 Decode Trace，通过 [analyze_traces.py](../scripts/analyze_traces.py) 对 CUDA Stream 区间求并集：
  * **Baseline（Profiler 下 154.50 ms/step）**：GPU 时间线活跃时间仅 **`29.59 ms`（19.15%）**，Idle Gap 高达 **`124.91 ms`（80.85%）**；单步触发 **`576` 次 `aten::item`**（恰好 = `36 层 × 8 请求 × 2`）、**`581` 次 `cudaStreamSynchronize`**、**`4,045` 次 `cudaLaunchKernel`**。
  * **Profiler 扰动校正（【事后定量分析】）**：Baseline 无 Profiler TPOT 为 `100.94 ms`，Profiler 下为 `154.50 ms`，说明 Eager 高频小算子记录引入了约 **`53.6 ms/step` 的 CPU 追踪扰动**（全部计入 Idle Gap）；即便扣除该扰动，真实无 Profiler 的 Idle Gap 仍高达 `100.94 - 29.59 ≈ 71.35 ms/step`（~70.7%）。
  * **Optimized（Profiler 下 25.60 ms/step，无 Profiler 22.11 ms）**：GPU 时间线活跃比例升至 **`83.67%`**（`21.42 ms`），Idle Gap 降至 **`4.18 ms`**（Profiler 扰动仅 `3.49 ms`）；`aten::item` 降至 **`0`**，`cudaLaunchKernel` 降至 **`4` 次 + `1` 次 `cudaGraphLaunch`**。

### 5. 技术方案及取舍
* **方案选择**：GPU 常驻 `int32` 空闲栈 + 固定地址 `StaticPageTable` + Triton 融合算子 + 分档 CUDA Graph（`[1, 2, 4, 8, 16, 32]`）。
* **取舍**：
  * 未采用 `torch.compile`：动态 `seq_lens` 易触发图重编译且启动慢；显式分档 `CUDAGraph` 行为完全确定。
  * 分档 Padding 浪费少量算力（如 `bs=3` 补到 `4`），但换取了有限档位和可控显存（通过逆序捕获共享 `_graph_pool`）。
  * 永久隔离 `dummy_row` 和 `dummy_slot = 0`，避免 Padding 写脏活跃请求的 KV Cache。

### 6. 实测结果（`Qwen3-8B` @ RTX 4090，`out_len=128` 统一消融）
* `B=8, L=512`：`V1 (SDPA Eager) = 70.43 ms` → `V2 (Triton Eager) = 32.0 ms 级` → **`V3 (BF16 Triton + CG) = 22.05 ms`（3.19×）** → **`V4 (INT8 Triton + CG) = 21.74 ms`（3.24×）**。
* `B=16, L=512`：`V1 = 104.93 ms` → **`V3 = 22.80 ms`（4.60×）** → **`V4 = 22.40 ms`（4.68×）**，Decode 吞吐从 `150.8 → 710.1 tok/s`（**4.71×**）。

### 7. 面试官可能连续追问的 5 个问题
1. 为什么在你的 Trace 里，Baseline 的 Idle Gap（124.91 ms）比无 Profiler 的总 TPOT（100.94 ms）还大？你怎么证明不是测量错乱？
2. 你们报告里说的“GPU 利用率从 19.15% 升到 83.67%”，这指的是 SM 利用率、计算吞吐利用率，还是 GPU 时间线活跃比例？区别是什么？
3. CUDA Graph 捕获时为什么要逆序 `reversed(capture_bs)` 并共享 `graph.pool()`？如果正序捕获会怎样？
4. 优化后为什么还剩下 `4.18 ms/step`（16.33%）的 Idle Gap？怎么把它进一步压到接近 0？（答：`Sampler.forward()` 末尾 `argmax.tolist()` 阻塞等待 Graph 完成；需引入 SGLang 式 Zero-Overhead Async Scheduling。）
5. 如果以后加上 Chunked Prefill（Prefill + Decode 混批），你这套纯 Decode 分档 CUDA Graph 还能直接用吗？怎么改？

### 8. 哪些结论仍然没有得到验证
* **未验证**：优化后 GPU Busy（21.42 ms）内部的真实硬件 **SM Occupancy**、**Tensor Core 利用率**与 **实际 DRAM 事务带宽**（受限于服务器 `ncu` 返回 `ERR_NVGPUCTRPERM`，无法采集硬件性能计数器）。
* **未验证**：Zero-Overhead Async Scheduling 消除残余 `4.18 ms` 同步空泡后的实际收益（尚未实现）。

---

## 案例 2：INT8 KV Cache 容量翻倍但短上下文延迟收益较小的原因

### 1. 真实问题及复现方式
* **【实际工程经历】**：完成真实 Per-token-head INT8 KV Cache（底层 `torch.int8` + 独立 FP16 Scale + 片上 SRAM 反量化）后，在固定 2.00 GiB KV 预算下容量从 `14,563 → 28,679 tokens`（**1.97×**），但在 `B=8, L≈340` 时 Decode TPOT 仅从 `22.37 ms → 22.11 ms`（仅快 **1.16%**）。
* **复现命令**：
  ```bash
  PYTHONPATH=. python3 scripts/run_ablation_v0_v4.py --batches 1 4 8 16 --ctxs 512 2048 4096 --out-len 128 --repeats 2
  python3 scripts/analyze_int8_boundary.py
  ```

### 2. 关键源码位置
* 量化池与字节计算：[minisgl/memory/kv_cache.py](../minisgl/memory/kv_cache.py)（`QuantizedKVCachePool`）
* 融合量化写入：[minisgl/kernels/kv_quant.py](../minisgl/kernels/kv_quant.py)（`quant_and_store_kv_kernel`）
* 片上反量化解码：[minisgl/kernels/paged_attention.py](../minisgl/kernels/paged_attention.py)（`paged_attention_decode_kernel`）
* 修正后的精确访存模型与样本外验证：[scripts/analyze_int8_boundary.py](../scripts/analyze_int8_boundary.py)

### 3. 原理与数学模型（修正 GB/GiB 与活跃权重后的精确推导）
* **严格区分十进制 GB（$10^9$ B）与二进制 GiB（$2^{30}$ B）**：
  * `Qwen3-8B` 官方总权重 = `16,381,470,720 B`（`16.381 GB` / `15.256 GiB`）。
  * **关键修正**：`embed_tokens`（`151,936 × 4096 × 2 = 1,244,659,712 B`）在 Decode 阶段仅做稀疏查表（读 `B × 8,192 B`），**并不全量读取**；实际每步 Decode 全量读取的活跃权重为 `36 层 (13,892,143,104 B) + norm (8,192 B) + lm_head (1,244,659,712 B)` = **`15,136,811,008 Bytes`（15.137 GB / 14.097 GiB）**。
  * **单 Token KV 字节数（GQA 4:1，8 KV Heads, D=128, 36 层）**：
    * BF16：`36 × 2 × 8 × 128 × 2 = 147,456 B/tok`（`144.000 KiB`）
    * INT8（含 1.56% FP16 Scale）：`73,728 + 1,152 = 74,880 B/tok`（`73.125 KiB`，压缩比 **1.97×**）
  * **精确交叉点（KV 读取量 == 活跃权重读取量）**：
    * BF16：`15,136,811,008 / 147,456` = **`102,653` 活跃 tokens**
    * INT8：`15,136,811,008 / 74,880` = **`202,147` 活跃 tokens**
  * **阿姆达尔定律**：在 `B=8, L=512`（`4,096` tokens）时，BF16 KV 仅 `0.604 GB`，占总活跃访存（`15.137 + 0.604 = 15.741 GB`）的 **3.8%**，将其减半的理论端到端上限仅 **~1.9%**！

### 4. 排查过程和证据
* **【实际工程经历】**：
  1. Phase 2 Profiling 证实 `B=8, L≈340` 时 GEMM 占 GPU Busy 时间的 **83.0%（17.78 ms）**，Attention 仅占 **4.4%（0.948 ms）**。
  2. **独立 Shape 样本外验证（9 组实测 V3 vs V4，`out_len=128`）**：
     * `B=8, L=512`：BF16 `22.05 ms` vs INT8 `21.74 ms`（**+1.4%**）
     * `B=8, L=2048`：BF16 `25.84 ms` vs INT8 `24.68 ms`（**+4.7%**）
     * `B=4, L=4096`：BF16 `29.23 ms` vs INT8 `27.69 ms`（**+5.6%**）
     * `B=1, L=4096`：BF16 `26.64 ms` vs INT8 `25.11 ms`（**+6.1%**）
     * **最核心的容量证据**：在 **`B=8, L=4096`** 和 **`B=16, L=2048`** 下，**V1/V2/V3（BF16）全部 OOM，而 V4（INT8）成功运行**（`B=16, L=2048` 峰值仅 `20.96 GiB`，Decode 吞吐达 **`618.2 tok/s`**）！
  3. **【事后定量分析】暴露的简单带宽模型误差**：用恒定 `830.1 GB/s` 带宽预测 9 组独立 Shape 时，中大 Batch（`B=8, L=512`）误差仅 `0.63%`，但小 Batch 长序列（`B=1, L=4096`）误差高达 **`17.76%`**（预测 `21.91 ms` vs 实测 `26.64 ms`）—— 根因是未开 Split-KV 时 `B=1` 仅启动 32 CTA，SM 利用率不足导致实际有效带宽远低于 830 GB/s！

### 5. 技术方案及取舍
* 基于 `Qwen3-8B` 离群值分析（Layer 17 V Head 比值 18.02×，Per-tensor 余弦仅 0.986255）选定 **Per-token-head 对称 INT8 + FP16 Scale**，兼顾 0.99996 精度与流式在线写入；Phase 1 修复了 FP16 Scale `1e-8` 下溢为 `0.0` 的 Bug（改用 `1e-5` 下限）。

### 6. 实测结果
* **容量**：同 2.0 GiB 预算 `14,563 → 28,679 tokens`（1.97×）；24 GiB 4090 上直接解锁 BF16 OOM 的 `B=8, L=4096` 与 `B=16, L=2048`（吞吐 `618.2 tok/s`）。
* **精度（WikiText-2-raw-v1 test，8 段 × 128 Decode tokens = 1,024 tokens）**：`BF16 SDPA PPL = 12.757`、`BF16 Triton = 12.722`（`mean_kl_impl = 0.00106`）、**`INT8 Triton = 12.668`**（`mean_kl_quant = 0.00653`，精度几乎无损）。

### 7. 面试官可能连续追问的 5 个问题
1. 计算 `Qwen3-8B` Decode 权重访存时，为什么要把 `embed_tokens`（1.24 GB）减掉，而 `lm_head`（1.24 GB）不能减？
2. 为什么你的简单访存模型在 `B=8, L=512` 误差只有 0.63%，但在 `B=1, L=4096` 误差飙到 17.76%？这说明模型漏掉了什么物理因素？
3. 在 `B=16, L=1024` 且 `BLOCK_N=32` 时，为什么 INT8（100.51 µs）反而比 BF16（88.58 µs）慢了 13.5%？
4. 如果把 `Qwen3-8B` 权重也做成 W4A16（4-bit 权重），KV 与权重的交叉点会移到多少 token？此时 INT8 KV Cache 的延迟收益会怎么变？
5. **【理论推测】**在 80 GB H100 / 96 GB H20 上，INT8 KV Cache 的角色与 24 GB RTX 4090 有何不同？为什么 Hopper 上往往优先用 FP8 而不是 INT8？

### 8. 哪些结论仍然没有得到验证
* **未验证**：H100 / H20 上的实际表现（仅基于公开规格做理论分析，无实测数据）。
* **未验证**：`L = 8192 / 16384` 超长上下文下的 WikiText-2 PPL 衰减趋势（当前 PPL 实测覆盖 `prefix=512, eval=128`）。
* **未验证**：与 FlashInfer / FlashAttention-2/3 的同口径对比（当前环境未安装 `flashinfer` / `flash_attn`）。

---

## 案例 3：RadixCache 前缀被错误驱逐导致的槽位冲突

### 1. 真实问题及复现方式
* **【实际工程经历】**：Phase 1 代码审查时发现 `Scheduler._schedule_prefill` 存在 TOCTOU 竞态：先 `match_prefix()` 匹配前缀，再调用 `_ensure_kv_capacity()`，最后才 `inc_lock_ref()`。容量紧张时 `_ensure_kv_capacity()` 触发 `evict()`，把刚刚命中的未加锁前缀节点直接驱逐并回收槽位，随后 `alloc()` 又把同一批物理槽位分给该请求的后缀。
* **复现命令**：
  ```bash
  PYTHONPATH=. pytest tests/test_phase1_regressions.py -v
  ```

### 2. 关键源码位置
* 缺陷与修复：[minisgl/scheduler/scheduler.py](../minisgl/scheduler/scheduler.py)（`_schedule_prefill`）
* 回归测试：[tests/test_phase1_regressions.py](../tests/test_phase1_regressions.py)（`test_bug1_prefill_matched_prefix_must_not_be_evicted_before_lock`、`test_bug1_deferred_prefill_rolls_back_lock_ref_and_reschedules_cleanly`）

### 3. 原理与状态不变量
* `RadixCache` 安全运行的**核心不变量**：任何已被请求引用的路径（从匹配节点到 `root`）必须满足 `lock_ref >= 1`；`evict()` 仅允许驱逐 `lock_ref == 0` 且无子节点的叶子节点。
* 若在 `match_prefix()` 与 `inc_lock_ref()` 之间插入可能触发 `evict()` 的操作，即破坏该不变量，导致同一物理槽位同时归属于“前缀”和“新分配后缀”（Slot Aliasing）。

### 4. 排查过程和证据
* **【实际工程经历】**：在修复前先运行回归测试，旧代码直接暴露确凿证据：
  * 构造容量=8、缓存前缀 `[1,2,3,4]` 占 4 槽位、运行中请求 `r-run` 占 2 槽位（剩 2 槽位）；等待请求 `r-wait` 命中 4 槽位前缀、需新分 3 槽位。
  * 旧代码失败日志打印出 `r-wait` 的 `page_table` 行变为 **`[4, 3, 2, 1, 3, 2, 1]`** —— 槽位 `3, 2, 1` 在同一请求内发生致命重叠！

### 5. 技术方案及取舍
* **最终方案**：`match_prefix()` 返回后**立即 `inc_lock_ref(prefix_node)`**；若随后的 `_ensure_kv_capacity(need_tokens)` 失败（无论是延期等待还是抛 `KVPoolOutOfMemoryError`），立刻对称调用 `dec_lock_ref(prefix_node)` 回滚，确保引用计数不泄漏。
* **备选方案及放弃原因**：在 `evict()` 增加 `exclude_nodes` 参数会侵入 `BasePrefixCache` 接口且难以处理多请求同批准入时的级联保护。

### 6. 实测结果
* 6 个 Phase 1 回归测试在修复前 **6/6 FAIL**，修复后 **6/6 PASS**（全量 CPU 测试 **23/23 PASS**），延期请求重新调度后页表 7 个槽位互不重复且结束后驱逐实现 **0 槽位泄漏**。

### 7. 面试官可能连续追问的 5 个问题
1. 如果 `r-wait` 延期后回滚了 `lock_ref`，在它等待期间另一条高优先级请求进来了，把那个前缀驱逐掉了怎么办？（完全合法！下次 `r-wait` 被重新调度时会重新调用 `match_prefix()`，按最新树状态计算 `prefix_len` 和 `need_tokens`。）
2. 如果同一批 Prefill 循环里先准入了请求 A（锁住了前缀 P），紧接着请求 B 也命中了前缀 P 但容量不够延期回滚，会不会误把请求 A 的锁也解了？（不会，因为 `lock_ref` 是引用计数而非布尔值，A 加到 1，B 加到 2，B 回滚减回 1，A 依然安全锁定。）
3. `match_prefix()` 内部可能会触发 `_split_node()` 分裂边，分裂时 `new_mid.lock_ref` 为什么要继承 `child.lock_ref`？如果继承错了（设为 0）会出什么问题？
4. 如果在 `inc_lock_ref` 之后、`popleft` 之前有其他代码抛出未知异常，怎么保证 `lock_ref` 不会泄漏？（用 RAII / Python Context Manager 封装 pin/unpin，未显式 `commit()` 则 `__exit__` 自动回滚。）
5. 除了前缀驱逐竞态，你在 Phase 1 还查出了哪些真实 Bug？（`max_seq_len` 越界导致 Prefill 泄漏 KV/行号与 Decode 越界写、`StaticPageTable` double-free、FP16 Scale `1e-8` 下溢为 `0.0`、Softmax 空块 NaN。）

### 8. 哪些结论仍然没有得到验证
* **未验证**：高并发多线程 / 异步调度器下 `RadixCache` 的线程安全（当前 Mini-SGLang 调度器为单线程事件循环，无需互斥锁）。

---

## 案例 4：小 Batch、长上下文场景下的 Split-KV 优化

### 1. 真实问题及复现方式
* **【实际工程经历】**：标准 `paged_attention_decode_kernel` 的 Grid 为 `(batch_size, num_q_heads)`。在 `Qwen3-8B`（`num_q_heads = 32`）上，当 `batch_size = 1` 时仅启动 **32 个 CTA**，而 RTX 4090 有 **128 个 SM**，导致 **75% 的 SM 完全闲置**；同时这直接导致我们在案例 2 中观察到 `B=1, L=4096` 端到端 TPOT 高达 `26.64 ms`（远慢于满带宽预测）。
* **复现命令**：
  ```bash
  PYTHONPATH=. pytest tests/test_triton_and_quant.py -v
  PYTHONPATH=. python3 scripts/bench_triton_kernels.py --device cuda:0
  ```

### 2. 关键源码位置
* 两阶段 Split-KV Kernel：[minisgl/kernels/paged_attention.py](../minisgl/kernels/paged_attention.py)（`paged_attention_decode_splitk_stage1_kernel` + `paged_attention_decode_splitk_reduce_kernel`）
* 正确性测试：[tests/test_triton_and_quant.py](../tests/test_triton_and_quant.py)
* 热/冷 L2 缓存微基准：[scripts/bench_triton_kernels.py](../scripts/bench_triton_kernels.py)（冷缓存通过每轮前清零 128 MiB dummy buffer 冲刷 L2）

### 3. 原理与数学模型
* **Stage 1**（Grid = `(B, Hq, NUM_SPLITS)`）：将序列 `[0, seq_len)` 按 `BLOCK_N` 对齐均分为 $S$ 段，每个 CTA 独立计算局部输出 $O_s$ 与精确对数和指数 $L_s = m_s + \ln(l_s)$。
* **Stage 2**（Grid = `(B, Hq)`）：令 $L_{\max} = \max_s L_s$，权重 $w_s = e^{L_s - L_{\max}}$，精确归约合并：
  $$O = \frac{\sum_{s=1}^{S} w_s O_s}{\sum_{s=1}^{S} w_s}$$
  数学上与单遍 Online Softmax 严格等价。
* **并发度权衡**：总 CTA 数从 $B \cdot H_q$ 增至 $B \cdot H_q \cdot S$；当 $S$ 过小时 SM 吃不饱，当 $S$ 过大时 `mid_out`/`mid_lse` 中间读写与 Stage 2 归约开销反超收益，呈现典型 **U 型曲线**。

### 4. 排查过程和证据（RTX 4090 真实冷/热缓存与分片扫描数据）
* **【实际工程经历】**：
  * **正确性**：`tests/test_triton_and_quant.py` 4/4 PASS（Split-KV BF16 cos > 0.9999，INT8 cos > 0.999）。
  * **冷 L2 缓存实测（[reports/triton_microbench.json](../reports/triton_microbench.json)）**：
    * `B=1, L=8192`（BF16）：`513.02 µs → 99.33 µs`（**5.16×**，有效载荷带宽 `65.4 → 337.8 GB/s`）
    * `B=1, L=8192`（INT8）：`431.10 µs → 80.90 µs`（**5.33×**，且 INT8 Split-KV 比 BF16 Split-KV 再快 **1.23×**）
    * `B=4, L=2048`（INT8）：`118.78 µs → 58.37 µs`（**2.04×**）
  * **经典负结果（`B=16, L=1024`，热 L2）**：BF16 `109.57 → 123.90 µs`（**0.88× 变慢**），INT8 `101.38 → 118.78 µs`（**0.85× 变慢**）—— 因 `16 × 32 = 512 CTA` 已打满 128 SM，Split-KV 成为纯负开销。
  * **`num_splits` U 型曲线实测（[reports/splitk_num_splits_sweep.json](../reports/splitk_num_splits_sweep.json)，INT8 冷缓存）**：
    * `B=1, L=8192`（`std=431.10 µs`）：`S=2 (274.43 µs, 1.57×) → S=4 (187.39 µs, 2.30×) → S=8 (81.92 µs, 5.26× 最优) → S=16 (205.82 µs, 2.09×) → S=32 (282.62 µs, 1.53×)`。
    * `B=4, L=2048`（`std=137.22 µs`）：`S=4` 达最优（`59.39 µs, 2.31×`）。

### 5. 技术方案及取舍
* 实现独立两阶段 Split-KV Kernel 并通过全量精度与微基准验证，但**暂未硬编码替换默认 Decode 路径**，因为大 Batch 下 Split-KV 会倒退 12%–15%，必须配合基于 `(B, seq_len)` 的启发式路由与预分配静态 `mid_out/mid_lse` 缓冲接入 CUDA Graph。

### 6. 实测结果
* 低并发长序列（`B=1, L=8192`）单算子提速 **5.16×–5.33×**；大并发（`B=16, L=1024`）证实不可盲目开启（0.85× 负收益）。

### 7. 面试官可能连续追问的 5 个问题
1. 为什么冷缓存下 Split-KV 在 `B=1, L=8192` 提速 5.33×，而热缓存下只提速 3.29×？你怎么做冷缓存测试的？
2. 为什么 `B=1, L=8192` 时 `num_splits=8`（256 CTA）比 `num_splits=4`（128 CTA）快了 2.3×，而到 `num_splits=16` 又突然变慢 2.5×？
3. Stage 2 归约如果某个分片恰好 `start_block >= end_block`（空分片），怎么避免 `exp(-inf - (-inf)) = NaN`？（我们在 Stage 1 对空分片写 `-inf` 与 `0`，Stage 2 用 `safe_max = tl.where(max_lse > -inf, max_lse, 0.0)` 保护。）
4. 如果要把 Split-KV 接入分档 CUDA Graph，`mid_out` 和 `mid_lse` 怎么分配？路由条件 `seq_len` 是动态变化的，CUDA Graph 里怎么决定走标准 Kernel 还是 Split-KV？
5. 能不能把 GQA 4:1 的 4 个 Q head 合并进同一个 CTA 来减少 4× KV 读取，同时再叠 Split-KV？

### 8. 哪些结论仍然没有得到验证
* **未验证**：将 Split-KV 接入 `TritonAttentionBackend` + `CudaGraphRunner` 后的 `Qwen3-8B` 端到端 `B=1, L=4096/8192` TPOT 实测收益（当前仅完成了单算子微基准与正确性测试，端到端集成列为下一阶段任务）。
* **未验证**：与 FlashInfer `BatchDecodeWithPagedKVCacheWrapper` / FlashAttention 的同口径算子耗时对比（环境未安装）。
