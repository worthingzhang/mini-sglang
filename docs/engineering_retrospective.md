# Mini-SGLang 工程复盘（Engineering Retrospective）

> 本文档整理了项目开发（Git 历史记录）与第二阶段深度审查/Profiling 中**真实发生且有实测证据**的 6 个典型工程案例。每个案例严格区分**历史记录**、**此次新实验**与**事后归因**，不虚构任何未发生的故障或数据。

---

## 案例 1：`model.to(bfloat16)` 静默降级 RoPE `inv_freq` 导致第 25 步 Token 翻转（历史记录）

### 问题背景
在实现 `Qwen3ForCausalLM` 与 HuggingFace `transformers` 的逐 Token Greedy Decoding 精度对齐测试（[tests/test_qwen3_alignment.py](../tests/test_qwen3_alignment.py)）时，需要在 `bfloat16` 下实现 32 步 100% 逐 Token 一致。

### 发现的异常现象
- Prompt 1（`"The key idea behind KV cache in LLM inference is"`）：32 tokens 100% 一致，但 Prefill logits `max_diff = 0.1875`。
- Prompt 2（`"1 + 2 + 3 + 4 + 5 ="`）：前 25 步完全一致，**第 25 步出现分叉**（HF 输出 `' consider'`，Mini 输出 `' want'`）。

### 最初的假设
最初怀疑是 `TorchSDPABackend` 中 `F.scaled_dot_product_attention(..., enable_gqa=True)` 与 HuggingFace 的 `repeat_kv` + `SDPA` 走了不同的底层 CUDA 内核路径，或者非连续张量 `transpose(0, 1)` 影响了 SDPA 分发。

### 如何验证或排除这些假设
1. 将 `TorchSDPABackend` 改为显式 `repeat_interleave` + `.contiguous()` 后重跑，`max_diff` 依然纹丝不动（`0.1875` / `0.171875`），**排除 SDPA 路径假设**。
2. 编写逐层、逐子模块 Forward Hook 对比第 0 层输出：
   - `embed_tokens diff = 0.0`
   - `input_layernorm diff = 0.0`
   - `q_norm / k_norm diff = 0.0`
   - **`rotary_emb` 输出 `rope q diff = 0.1484375`，`rope k diff = 0.234375`**！

### Profiling / 实验证据
定位到第 0 层 `rotary_emb` 即产生 0.234 的巨大误差，而 `q_norm` 误差为 `0.0`，直接锁定 `RotaryEmbedding`。

### 真正根因
[minisgl/layers/rotary.py](../minisgl/layers/rotary.py) 中 `inv_freq` 通过 `register_buffer("inv_freq", ..., persistent=False)` 注册为 `float32` buffer；但 `from_pretrained` 调用 `model.to(dtype=torch.bfloat16)` 时，**PyTorch 的 `nn.Module.to(dtype)` 会把所有浮点 Buffer 一并强转为 `bfloat16`**。`rope_theta = 1,000,000` 的高频/低频倒数在 `bfloat16`（仅 7 位尾数）下严重丢失精度。

### 尝试过的解决方案
- 方案 A：在 `forward()` 中每次临时按 `float32` 重算 `inv_freq`（增加每次前向开销）。
- 方案 B：重写 `RotaryEmbedding._apply(self, fn)`，在 `.to()` 执行后强制将 `self.inv_freq` 恢复为目标设备上的 `float32`。

### 为什么选择最终方案
选择方案 B（并在 `meta` 初始化中显式以 `float32` 物化 `inv_freq`），既彻底免疫外部 `.to(dtype)` 调用，又零运行时额外开销。

### 优化前后数据
- 修复前：`rope q/k diff = 0.15~0.23`，Prefill `max_diff = 0.1875`，Prompt 2 第 25 步分叉。
- 修复后：`tests/test_qwen3_alignment.py` 全部 32 步 **100% 逐 Token 与 HF 一致**。

### 付出的代价和仍然存在的问题
`_apply` 覆写依赖 `self.rope_theta` 与 `self.head_dim` 未被动态修改；若未来支持 YaRN / Dynamic NTK RoPE 缩放，需要同步更新 `_apply` 逻辑。

### 如果重新设计会怎么做
在模型初始化阶段就使用 `torch.set_default_dtype` 与独立 `RoPE` 预计算表（`cos_sin_cache`，fp32 计算后查表），避免对整个模型调用笼统的 `.to(dtype)`。

---

## 案例 2：`Qwen3-8B` 加载耗时 3m36s 及 Meta-Device 初版 OOM（历史记录）

### 问题背景
将验证模型从 `Qwen3-0.6B` 升级为 `Qwen/Qwen3-8B`（16.38 GiB BF16 权重），运行 [scripts/profile_kv_outliers.py](../scripts/profile_kv_outliers.py) 时发现启动极慢。

### 发现的异常现象
- 首次加载 `Qwen3-8B` 耗时 **3 分 36 秒**；
- 改为 `with torch.device("meta"): model = cls(hf_config)` + `model.to_empty(device=device).to(dtype=dtype)` 后，立刻在 RTX 4090（24 GiB）上触发 `CUDA out of memory`（尝试分配 ~32 GiB）。

### 最初的假设
最初以为是 `/data/shared/Qwen3-8B` 磁盘 I/O 慢导致 3 分半加载时间；后来发现 CPU 初始化占据了绝大部分时间。

### 如何验证或排除这些假设
- 观察 `nvidia-smi` 与 `to_empty` 报错堆栈：未设置默认 dtype 时，`nn.Linear` 在 `meta` 设备上默认以 `float32` 建图，因此 `to_empty(device="cuda:0")` 先在 GPU 上分配 32 GiB 的 FP32 参数空间，在调用 `.to(dtype=bfloat16)` 之前就 OOM。

### Profiling / 实验证据
- 原实现：CPU 分配并随机初始化 32 GiB FP32 参数 → 转 BF16 → 搬到 GPU → 再被 safetensors 覆盖，总耗时 **216 秒**。
- 修复后（`torch.set_default_dtype(dtype)` 包裹 `meta` 构造 + `to_empty(device)`）：[scripts/run_qwen3_8b_benchmarks.py](../scripts/run_qwen3_8b_benchmarks.py) 实测加载耗时 **5.34 秒**。

### 真正根因
1. PyTorch `nn.Linear` 默认执行 Kaiming 随机初始化且默认精度为 `float32`，对 8B 推理模型属于纯浪费。
2. `to_empty(device)` 不接受 `dtype` 转换，直接按参数当前 dtype（FP32）分配显存。

### 尝试过的解决方案
- 方案 A：`with torch.device("meta"):` 后直接 `to_empty(device).to(dtype)` → 24 GB 卡 OOM。
- 方案 B：`try/finally` 包裹 `torch.set_default_dtype(dtype)` + `with torch.device("meta"):` + `model.to_empty(device=device)`。

### 为什么选择最终方案
方案 B 峰值显存严格等于模型实际 BF16 权重（16.38 GiB），零 CPU 随机初始化开销，代码仅 8 行（[minisgl/models/qwen3.py](../minisgl/models/qwen3.py)）。

### 优化前后数据
- 加载时间：**216s → 5.34s（提速 40.4×）**；峰值初始化显存从 32+ GiB（OOM）降至 **16.38 GiB**。

### 付出的代价和仍然存在的问题
`torch.set_default_dtype` 是线程全局状态，在多线程并发加载不同精度模型时不安全（当前为单进程单模型初始化，无并发冲突）。

### 如果重新设计会怎么做
在自定义 `ColumnParallelLinear` / `RowParallelLinear` 构造函数中显式传入 `dtype` 和 `device` 参数，彻底摆脱对全局 `default_dtype` 的依赖。

---

## 案例 3：`Scheduler._schedule_prefill` 前缀命中后先驱逐再加锁导致槽位碰撞（Phase 1 新发现）

### 问题背景
Phase 1 全面代码审查时，重点检查 Continuous Batching 与 `RadixCache` 联动下的引用计数生命周期。

### 发现的异常现象
编写回归测试 [tests/test_phase1_regressions.py](../tests/test_phase1_regressions.py)（`test_bug1_prefill_matched_prefix_must_not_be_evicted_before_lock` 与 `test_bug1_deferred_prefill_rolls_back_lock_ref_and_reschedules_cleanly`），在旧版本代码上运行直接暴露严重数据损坏：
- 预期抛出 `KVPoolOutOfMemoryError` 或延期等待；
- 实际旧代码强行准入请求，且 `page_table` 中该请求的物理槽位变为 **`[4, 3, 2, 1, 3, 2, 1]`** —— 槽位 `3, 2, 1` 在同一请求内被重复使用（Slot Aliasing）！

### 最初的假设
怀疑在内存紧张时，`match_prefix()` 返回的 `prefix_node` 在未加锁前被 `_ensure_kv_capacity()` 触发的 `RadixCache.evict()` 回收。

### 如何验证或排除这些假设
构造最小复现：总容量 6 槽位，缓存前缀 `[1, 2, 3, 4]` 占 4 槽位（`lock_ref = 0`），剩 2 空闲槽位；新请求 `[1, 2, 3, 4, 5, 6, 7]` 命中 4 槽位前缀、需新分配 3 槽位。旧代码在 `_ensure_kv_capacity(3)` 时驱逐了 `[4, 3, 2, 1]`，随即 `alloc(3)` 重新分到了 `[3, 2, 1]`。

### Profiling / 实验证据
Phase 1 回归测试失败日志中直接打印出 `page_table` 行 `[4, 3, 2, 1, 3, 2, 1]`，证实了前缀槽位被驱逐并覆盖。

### 真正根因
[minisgl/scheduler/scheduler.py](../minisgl/scheduler/scheduler.py) 旧版 `_schedule_prefill` 调用顺序错误：`match_prefix()` → `_ensure_kv_capacity()` → `inc_lock_ref()`，存在明显的时间窗口（TOCTOU 竞态）。

### 尝试过的解决方案
- 方案 A：在 `evict()` 中传入一个 `exclude_node` 集合跳过刚命中的节点（侵入 `BasePrefixCache` 接口，维护复杂）。
- 方案 B：在 `match_prefix()` 后**立即 `inc_lock_ref(prefix_node)`**，若 `_ensure_kv_capacity()` 失败（延期或抛 OOM）则在退出分支中**对称调用 `dec_lock_ref(prefix_node)` 回滚**。

### 为什么选择最终方案
方案 B 复用现有的 `lock_ref` 不变量（“任何正在使用的路径 `lock_ref > 0`”），不污染 `RadixCache` 接口，且回滚路径清晰可控。

### 优化前后数据
- 修复前：2 个 Bug #1 回归用例全部 FAIL（静默槽位碰撞 / 漏抛 OOM）。
- 修复后：全部 6 个 Phase 1 回归用例 + 17 个既有 CPU 单测 **23/23 PASS**，且延期后重新调度 0 槽位泄漏。

### 付出的代价和仍然存在的问题
增加了异常/延期分支的回滚心智负担；若未来在 `inc_lock_ref` 和 `popleft` 之间新增其他可能抛异常的逻辑，必须用 `try/except` 兜底回滚。

### 如果重新设计会怎么做
把 `inc_lock_ref / dec_lock_ref` 封装为 Python Context Manager（或 RAII guard 对象），默认在未显式 `.commit()` 时自动回滚 `lock_ref`。

---

## 案例 4：FP16 Scale 下溢为 `0.0` 与 `StaticPageTable` 越界/资源泄漏（Phase 1 新发现）

### 问题背景
Phase 1 审查 INT8 量化内核（[minisgl/kernels/kv_quant.py](../minisgl/kernels/kv_quant.py)）与静态页表边界（[minisgl/memory/page_table.py](../minisgl/memory/page_table.py)）。

### 发现的异常现象
1. 对全零或极小幅值（`1e-6`）的 K/V 向量量化写入后，`k_scale_buffer` 中存下的 FP16 scale 变为 **`0.0`**。
2. 当请求长度超过 `max_seq_len` 时，Prefill 抛 `ValueError` 后已分配的 KV 槽位从 14 掉到 11（永久泄漏 3 槽位）；Decode 增长超过 `max_seq_len` 时无界写入导致越界。

### 最初的假设
1. FP16 最小正非规格化数为 $2^{-24} \approx 5.96 \times 10^{-8}$，`clamp(min=1e-8)` 落入下溢区间。
2. Prefill 先分配资源再在 `write_prefill` 检查长度；Decode 压根没检查 `total_len > max_seq_len`。

### 如何验证或排除这些假设
编写 `test_bug2_*` 与 `test_bug3_int8_fp16_scale_never_underflows_to_zero`，旧代码上 4 个用例全部精准复现失败（打印出 `tensor([[0., 0.], [0., 0.]], dtype=torch.float16)` 与 `assert 11 == 14`）。

### Profiling / 实验证据
回归测试实测输出直接确认了 FP16 scale 下溢与 KV 槽位泄漏。

### 真正根因
1. `kv_quant.py` 与 `kv_cache.py` 沿用了 FP32 习惯的 `1e-8` 下限，未考虑 FP16 表示范围。
2. `scheduler.py` 缺少前置 `max_seq_len` 准入校验与 Decode 长度截断，`page_table.py` 缺少 `_active_rows` 防 double-free。

### 尝试过的解决方案
- Scale 下溢：方案 A 改用 FP32 存 scale（元数据翻倍到 3.1%）；方案 B 保持 FP16 scale 并将下限提升至 `1e-5`（高于 FP16 最小非规格化数 160×）。
- 页表越界：Prefill 前置校验 `len(full_tokens) > max_seq_len`；Decode 在 `update_after_step` 触及 `max_seq_len` 时标记 `FINISHED_LENGTH`。

### 为什么选择最终方案
方案 B 保持 1.56% 极低元数据开销，同时对幅值 `< 1.27e-3` 的向量在量化后仍能保持非零安全 scale 且无 NaN/Inf 风险。

### 优化前后数据
4 个回归测试从 FAIL 全部转为 PASS，资源零泄漏。

### 付出的代价和仍然存在的问题
`1e-5` 的 clamp 下限意味着幅值小于 `1e-5` 的极小噪声向量会被量化为 `0`（在正常 BF16 Transformer 激活分布中无影响，但若极端任务存在全局 `1e-6` 级激活则应切回 FP32 scale）。

### 如果重新设计会怎么做
在 `QuantizedKVCachePool` 配置中允许选择 `scale_dtype`（FP16 / FP32），并根据 `scale_dtype` 自动推导安全下限 `torch.finfo(scale_dtype).tiny`。

---

## 案例 5：Eager 模式下 `80.85%` GPU 空泡定位与消除（Phase 2 新实验）

### 问题背景
在 `Qwen3-8B`（`B=8`）上，原始 `TorchSDPABackend` Eager 实现的 Decode TPOT 高达 `100.94 ms/tok`，而 RTX 4090 读取 16.4 GB 权重的物理理论下界仅约 `16.3 ms`。

### 发现的异常现象
存在近 **6× 的理论与实测鸿沟**。

### 最初的假设
最初认为瓶颈主要在于 `TorchSDPABackend` 的 `repeat_interleave` 访存翻倍和 Python 循环调度。

### 如何验证或排除这些假设
通过 [scripts/analyze_traces.py](../scripts/analyze_traces.py) 对真实 5 步 Chrome Trace 的 CUDA Stream 区间求并集并统计所有 `cpu_op` 和 `cuda_runtime` 事件，精确量化了每一项开销（而非凭感觉或看 Trace 文件大小）。

### Profiling / 实验证据
- Baseline 单步（Profiler 下 154.50 ms）：GPU 真实运行仅 **29.59 ms（19.15%）**，**GPU Idle Gap 高达 124.91 ms（80.85%）**！
- 单步触发 **576 次 `aten::item`**、**581 次 `cudaStreamSynchronize`**、**4,045 次 `cudaLaunchKernel`**（仅驱动发射耗时 21.91 ms）。
- 切换静态页表 + Triton PagedAttention + 分档 CUDA Graph 后：GPU 利用率飙升至 **83.67%**，Idle Gap 暴降至 **4.18 ms（下降 29.9×）**，`aten::item` 归零，`cudaLaunchKernel` 降至 **4 次 + 1 次 `cudaGraphLaunch`**。

### 真正根因
1. `TorchSDPABackend` 在 36 层 × 8 请求的嵌套循环里调用 `.item()` 导致 576 次 CPU-GPU 强同步。
2. 细碎 PyTorch 算子在 Eager 模式下触发 4,045 次/步的 Kernel Launch 风暴。

### 尝试过的解决方案
- 仅用 Triton 算子消除 `.item()` 和 `repeat_interleave`（仍有 36 层数百个小算子的 Eager Launch 开销）。
- 叠加固定地址 `StaticPageTable` + 分档 `CudaGraphRunner`（`[1, 2, 4, 8, 16, 32]` + dummy slot padding）。

### 为什么选择最终方案
静态页表 + Triton + CUDA Graph 一次性消除了同步点与 Launch 风暴，把单步 TPOT 打到 **22.11 ms**（GEMM 占 GPU 时间的 83.0%，已逼近 4090 读 16.4 GB 权重的物理极限）。

### 优化前后数据
- 无 Profiler TPOT：**100.94 ms → 22.11 ms（4.57×）**
- 端到端吞吐：**75.6 tok/s → 290.0 tok/s（3.84×）**
- GPU 利用率：**19.15% → 83.67%（4.37×）**

### 付出的代价和仍然存在的问题
1. CUDA Graph 捕获阶段需要预先为每个档位分配静态缓冲并做 Warmup，启动时间增加数秒。
2. 仍残留 **4.18 ms/step** 的 Idle Gap，主要来自 `Sampler.forward()` 末尾 `argmax.tolist()` 的阻塞式 D2H 同步。

### 如果重新设计会怎么做
引入 **Zero-Overhead Async Scheduling**：CPU 提前 1 步在 GPU 执行当前 Graph 时异步构建下一个 Batch 的元数据，只在必要时做非阻塞事件同步。

---

## 案例 6：INT8 短上下文仅提速 `1.16%` 与 Triton 超参负结果复盘（Phase 4 & 5 新分析）

### 问题背景
完成真实 INT8 KV Cache（显存减半、容量 1.97×）后，在 `Qwen3-8B, B=8, L≈340` 实测中发现 TPOT 仅从 `22.37 ms` 降到 `22.11 ms`（+1.16%）；同时在 Triton 超参扫描中发现若干直觉相反的负结果。

### 发现的异常现象
1. KV 访存减半，但短上下文端到端延迟几乎不变（1.16%）。
2. Triton `BLOCK_N = 32` 时，**INT8（100.51 µs）反而比 BF16（88.58 µs）慢 13.5%**。
3. 将 `num_warps` 从 4 增加到 8 后，INT8 耗时从 **72.65 µs 恶化到 126.13 µs（慢 73.6%）**；增大 `BLOCK_N` 到 128 后，BF16 从 **80.84 µs 恶化到 122.21 µs（慢 51.2%）**。

### 最初的假设
最初预期 KV 压缩 2× 能在端到端带来 20%–30% 的延迟下降，且更大的 `num_warps` / `BLOCK_N` 会提高并行度。

### 如何验证或排除这些假设
1. 建立 Decode 访存 Roofline 模型（[scripts/analyze_int8_boundary.py](../scripts/analyze_int8_boundary.py)）并与 Phase 2 Trace 实测对照。
2. 在 `B=16, L=1024` 上对 9 组 `(BLOCK_N, num_warps)` 做系统微基准扫描。

### Profiling / 实验证据
- Trace 实测：`B=8, L=340` 下 GEMM 占 GPU 时间的 **83.0%（17.78 ms）**，Attention 仅占 **4.4%（0.948 ms）**。
- 访存模型：`Qwen3-8B` BF16 权重 17.59 GB，KV 访存要到 **$B \times L = 119,275$ tokens** 才追平权重访存；在 `B=8, L=340` 时 KV 仅占总访存量的 **2.2%**。
- 微基准实测：`(BLOCK_N=64, num_warps=4)` 在 BF16（80.84 µs, 830.1 GB/s）和 INT8（72.65 µs, 1.11× faster）下均为全局最优。

### 真正根因
1. **阿姆达尔定律 + 权重主导**：中小负载下 Decode 受限于 16.4 GB BF16 权重读取，KV 带宽缩减的绝对时间贡献有限。
2. **反量化指令开销 vs 带宽节省**：`BLOCK_N=32` 时循环次数翻倍，INT8 的 `int8->fp32` 转换与 Scale 加载指令开销盖过了带宽收益。
3. **寄存器压力与 Occupancy 悬崖**：`num_warps=8` 或 `BLOCK_N=128` 导致每 Block 寄存器占用剧增，压低每个 SM 的并发驻留 Block 数（Occupancy）。

### 尝试过的解决方案
- 选定 `(BLOCK_N=64, num_warps=4)` 作为默认配置；
- 针对小 Batch 长上下文 SM 利用率不足问题，补充实现了两阶段 `paged_attention_decode_splitk`（Split-KV + LSE 归约）。

### 为什么选择最终方案
用物理访存模型清晰界定 INT8 KV Cache 的真实定位：**在 24 GB RTX 4090 上其第一价值是 1.97× 容量（解锁 BF16 OOM 的高并发/长上下文负载），在 80–96 GB 工业卡（H100/H20）上跨越 119K Token 交叉点后才会同时兑现显著延迟收益**。

### 优化前后数据
- 选定 `(64, 4)` 相比次优 `(32, 8)` 提速 **2.57×**（72.65 µs vs 186.98 µs），同 2.00 GiB 预算容量从 **14,563 → 28,679 tokens（1.97×）**。

### 付出的代价和仍然存在的问题
当前 `paged_attention_decode` 尚未按 `(B, L)` 自动路由到 `paged_attention_decode_splitk`（且 Split-KV 需要额外 `mid_out`/`mid_lse` 静态缓冲才能融入 CUDA Graph）。

### 如果重新设计会怎么做
在 `CudaGraphRunner` 中预分配固定大小的 Split-KV 中间缓冲，并按 `B * num_q_heads < num_sms` 启发式自动切换标准 Kernel 与 Split-KV Kernel；若进一步优化短上下文 TPOT，优先叠加 **W4A16/FP8 权重量化**。
