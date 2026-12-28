# Mini-SGLang 面试准备指南（AI Infra 推理优化方向）

---

## 一、 项目介绍话术（30 秒 / 2 分钟 / 5 分钟）

### 30 秒版本（电梯演讲）
> 我从零实现了一个模块化 LLM 推理引擎 **Mini-SGLang**，在 `Qwen3-8B`（RTX 4090）上完成了 **Continuous Batching、RadixAttention 前缀缓存、零同步静态页表 + 分档 CUDA Graph、以及 Triton 融合 Per-token-head INT8 KV Cache（片上实时反量化 PagedAttention）**。通过 PyTorch Profiler 定位并消除了 Eager 模式下 80.85% 的 GPU 空泡（576 次 `.item()` 同步与 4,045 次 Kernel Launch/步），将 Decode TPOT 从 **100.94 ms 压至 22.11 ms（4.57×）**、端到端吞吐提升 **3.84×**，同时在相同 2.0 GiB KV 预算下将 Token 容量扩大 **1.97×** 且单算子余弦相似度保持 **0.999958**。

### 2 分钟版本（简历深挖开场）
> 这个项目分两阶段推进：
> 1. **第一阶段（核心引擎与精度对齐）**：我从零实现了 `Qwen3ForCausalLM`（包含 per-head QK-Norm、RoPE、GQA 4:1、SwiGLU）、Token 级 `PagedKVCachePool`、Prefill-first `Continuous Batching Scheduler`（含抢占与恢复）和基于压缩前缀树的 `RadixCache`（引用计数加锁 + LRU 级联驱逐），并通过了与 HuggingFace `transformers` 的 100% 逐 token Greedy 对齐。
> 2. **第二阶段（系统级与算子级性能优化）**：通过解析真实 `Qwen3-8B` Chrome Trace，我发现 Eager 模式下 GPU 真实利用率仅 **19.15%**，80.85% 的时间浪费在 576 次 `.item()` 隐式同步和 4,045 次 `cudaLaunchKernel` 上。为此我做了三层联动改造：
>    - **零同步静态显存地基**：用常驻 GPU 的 1D `int32` 栈替换 Python `deque`，启动时预分配固定地址 `StaticPageTable` 并预留 `dummy_row` / `dummy_slot=0`。
>    - **真实 INT8 KV Cache 与 Triton 融合算子**：先对 `Qwen3-8B` 做 K/V 离群值分析（发现 Layer 17 V 存在 18× Head 离群值，果断弃用 Per-tensor 选定 Per-token-head），编写 `quant_and_store_kv_kernel` 单次融合量化写入，以及 `paged_attention_decode_kernel` 在 SRAM/寄存器片上反量化 + Online Softmax，严禁全量写回 HBM。
>    - **分档 CUDA Graph**：对 `[1, 2, 4, 8, 16, 32]` 捕获执行图，重放前仅原地 `copy_` 与 dummy padding。
> 最终 GPU 利用率从 **19.15% → 83.67%**，TPOT 从 **100.94 ms → 22.11 ms（4.57×）**，同显存容量 **1.97×**，并建立了 Decode 物理访存模型解释了 INT8 在短/长上下文下的收益边界。

### 5 分钟版本（系统架构 + 难点 + Profiling 闭环）
在 2 分钟版本基础上，按以下节奏展开：
1. **数据流（1 min）**：从 `MiniSGLEngine.generate()` → `Scheduler` 准入与 `RadixCache` 前缀匹配/加锁 → `StaticPageTable` 写入物理槽位 → `ModelRunner`（Prefill 走 Eager / Decode 走 `CudaGraphRunner.replay()`）→ `Sampler` 采样与请求退休入树。
2. **最核心的 2 个正确性排错（1.5 min）**：讲述 `model.to(bfloat16)` 静默降级 RoPE `inv_freq` 导致第 25 步翻转，以及 Phase 1 查出的 `match_prefix` 先驱逐再加锁导致页表槽位碰撞（`[4, 3, 2, 1, 3, 2, 1]`）与回滚修复。
3. **最核心的性能闭环与反直觉发现（1.5 min）**：展示 Profiling 数据（80.85% Idle Gap → 16.33%，瓶颈转移到 83.0% GEMM），并主动抛出 **INT8 在短上下文仅提速 1.16%** 的深度物理访存分析（119K Token 交叉点、24 GB 卡上容量才是核心价值）。
4. **演进规划（1 min）**：指出当前剩余的 4.18 ms 采样同步空泡（Async Scheduling）与 12.3% Elementwise 耗时（RMSNorm/RoPE 融合），以及与生产级 SGLang/vLLM 的差距。

---

## 二、 请求进入到 Token 输出的完整执行过程

```text
[1] MiniSGLEngine.generate(prompts, sampling_params)
       │  Tokenizer.encode() -> 创建 Request(WAITING) 加入 Scheduler.waiting_queue
       ▼
[2] Scheduler.get_next_batch()  [Prefill-first 调度]
       ├─ 若 waiting_queue 非空且有空位 -> _schedule_prefill():
       │    a) 校验 len(full_tokens) <= max_seq_len
       │    b) RadixCache.match_prefix(full_tokens[:-1]) -> 立刻 inc_lock_ref(prefix_node)
       │    c) _ensure_kv_capacity(need_tokens) -> 不足则 evict() -> 仍不足则 dec_lock_ref 回滚延期
       │    d) StaticPageTable.alloc_req_slot() + KVPool.alloc(need_tokens) (GPU int32 栈切片)
       │    e) StaticPageTable.write_prefill() 写入前缀与新槽位 -> 返回 Ragged PREFILL Batch
       └─ 否则 -> _schedule_decode():
            a) 若 KV 不足且无法驱逐 -> _preempt_one_running() 抢占队尾请求回退 waiting_queue
            b) KVPool.alloc(B) + StaticPageTable.write_decode_batch() (单次向量化 GPU scatter)
            c) 返回 DECODE Batch (固定地址 page_table + req_pool_indices + seq_lens)
       ▼
[3] ModelRunner.forward(batch)
       ├─ Prefill -> Eager: Qwen3ForCausalLM -> QK-Norm -> RoPE -> TritonAttentionBackend.forward_prefill()
       │    (quant_and_store_kv_kernel 融合量化写入; 无前缀走 cuDNN SDPA，有前缀走 Triton Paged Prefill)
       └─ Decode  -> CudaGraphRunner.replay(batch):
            原地 copy_ 至静态缓冲 -> 未满档位填 dummy_row/dummy_slot=0 -> graph.replay()
            (36 层内每层: quant_and_store_kv_kernel + paged_attention_decode_kernel 片上反量化)
       ▼
[4] Sampler.forward(logits) -> Greedy / Top-k / Top-p -> next_token_ids
       ▼
[5] Scheduler.update_after_step(batch, next_token_ids)
       └─ 追加 token -> 若到达 EOS/Stop/max_new_tokens/max_seq_len:
            从 running_reqs 移除 -> dec_lock_ref -> RadixCache.insert(all_token_ids[:-1], slots_gpu)
            -> 释放 StaticPageTable 行号 -> 产出 GenerationOutput
```

---

## 三、 核心模块架构图与数据流图

```text
                      ┌─────────────────────────────────────────┐
                      │       MiniSGLEngine (engine.py)         │
                      └────────────────────┬────────────────────┘
                                           │
                      ┌────────────────────▼────────────────────┐
                      │         Scheduler (scheduler.py)        │
                      │  waiting_queue / running_reqs / Preempt │
                      └───────┬─────────────────────────┬───────┘
                              │                         │
        ┌─────────────────────▼──────┐       ┌──────────▼──────────────────┐
        │   Memory Subsystem         │       │  ModelRunner (model_runner) │
        │ • Paged / QuantizedKVPool  │       │  • Eager Prefill            │
        │   (GPU int32 free stack)   │       │  • CudaGraphRunner (Decode) │
        │ • StaticPageTable          │       └──────────────┬──────────────┘
        │   [max_reqs+1, max_seq]    │                      │
        │ • RadixCache (LRU + lock)  │       ┌──────────────▼──────────────┐
        └────────────────────────────┘       │   Qwen3ForCausalLM + Layers │
                                             │   • TritonAttentionBackend  │
                                             │   • quant_and_store_kv      │
                                             │   • paged_attention_decode  │
                                             └─────────────────────────────┘
```

---

## 四、 最有价值的三个技术难点
1. **RadixCache 引用计数与驱逐的竞态一致性**：`match_prefix` → `inc_lock_ref` → `_ensure_kv_capacity` → 失败回滚 `dec_lock_ref` 的原子性设计，避免刚命中的前缀在容量检查时被驱逐导致槽位碰撞；以及并发请求重复插入时释放多余槽位保证 0 泄漏。
2. **CUDA Graph 下的动态 Batch 与零同步静态化**：消除 Python `deque`、`.item()` 同步与动态页表分配，通过常驻 GPU `int32` 空闲栈、固定地址 `StaticPageTable`、以及 `dummy_row` / `dummy_slot = 0`（合法有限值零初始化）实现分档 Graph 捕获与无副作用 Padding。
3. **无 HBM 写回的 INT8 融合量化与片上反量化**：基于 `Qwen3-8B` 实测离群值特征选定 Per-token-head 粒度，解决 FP16 Scale `1e-8` 下溢为 `0.0` 的数值陷阱，并在 Triton `paged_attention_decode_kernel` 中将 INT8 块读入 SRAM 后在寄存器内乘 Scale 与 Online Softmax 融合计算。

## 五、 最有价值的三个性能优化案例
1. **消除 80.85% GPU 空泡（100.94 ms → 22.11 ms，4.57×）**：Chrome Trace 实测定位 576 次 `.item()` 与 4,045 次 `cudaLaunchKernel`，通过静态页表 + Triton + CUDA Graph 将 GPU 利用率从 19.15% 提至 83.67%。
2. **INT8 KV Cache 1.97× 容量突破 + 收益边界建模**：在 2.00 GiB 预算下容量从 14,563 扩至 28,679 tokens，单算子 `B=16, L=1024` 快 11.3%（72.65 µs vs 80.84 µs），并量化出 119K Token 权重/KV 访存交叉点。
3. **Meta-Device 原地按目标精度构建模型（216s → 5.34s，40.4×）**：解决 8B 模型 CPU FP32 随机初始化耗时与 24 GB 卡 32 GB 中间态 OOM 问题。

## 六、 实际遇到的失败方案及经验
1. **`BLOCK_N=32` 或 `num_warps=8` 导致 Triton 性能倒退**：在 `B=16, L=1024` 下，INT8 `(32, 8)` 耗时 186.98 µs，比 `(64, 4)` 的 72.65 µs 慢 **2.57×**；证明寄存器压力和 Occupancy 必须靠微基准实测而非拍脑袋。
2. **`meta` 设备未设 `default_dtype` 直接 `to_empty(cuda)` 触发 OOM**：教训是 PyTorch 的 `to_empty` 只迁设备不降精度，必须在建图上下文内指定目标精度。
3. **试图在短上下文（`B=8, L=340`）靠 INT8 KV 压低 20%+ 端到端 TPOT**：被阿姆达尔定律和 83% GEMM 权重访存占比教育，学会先算 Roofline 再定优化方向。

## 七、 与 vLLM / SGLang 的架构差异
| 维度 | Mini-SGLang（本项目） | 生产级 SGLang | 生产级 vLLM |
| :--- | :--- | :--- | :--- |
| **分页粒度** | Token-level（`page_size=1`） | Token-level / Page-level 可配 | Block-level（默认 16 tokens） |
| **前缀复用** | RadixTree（LRU + `lock_ref`） | RadixAttention + 分层缓存（L2 Host RAM） | Automatic Prefix Caching（Hash Block） |
| **调度策略** | Prefill-first 同步循环 | Zero-Overhead 异步提前调度 + Chunked Prefill | Chunked Prefill（Prefill+Decode 混批） |
| **Attention 后端** | 自研 Triton（BF16/INT8 + Split-KV） | FlashInfer / FA3 / Triton 多后端路由 | FlashAttention / FlashInfer / PagedAttn |
| **并行与服务化** | 单卡（预留 TP Linear 接口），离线 API | TP/PP/DP/EP + PD 分离 + ZMQ/HTTP 多进程 | TP/PP/DP + AsyncLLMEngine + OpenAI Server |

## 八、 距离生产级推理引擎还缺少什么
1. **Chunked Prefill（分块预填充）**：长 Prompt Prefill 会阻塞正在 Decode 的请求造成 TPOT 尖刺。
2. **Zero-Overhead Async Scheduling**：当前 `Sampler.forward()` 末尾 `argmax.tolist()` 仍留下 4.18 ms/step 的 CPU-GPU 同步空泡。
3. **融合 Elementwise 算子**：Norm/RoPE/SwiGLU 占优化后 GPU 时间的 12.3%（2.63 ms/step, 1,919 次小 Kernel）。
4. **多卡 Tensor Parallelism 与异步 HTTP/SSE 服务层**（ZMQ 前端/后端解耦、流式输出、请求取消与超时）。

## 九、 如果再给一周时间，优先优化什么（按 ROI 排序）
1. **Day 1–2：Zero-Overhead Async Scheduling** —— 消除残留的 4.18 ms 采样同步空泡，直接把 22.11 ms TPOT 再压低 ~15%。
2. **Day 3–4：Triton 融合 `RMSNorm + Residual` 与 `QK-Norm + RoPE`** —— 压缩 2.63 ms（12.3%）Elementwise 耗时。
3. **Day 5–6：Chunked Prefill + Split-KV 自动路由接入 CUDA Graph** —— 改善长上下文 TTFT/TPOT 公平性与小 Batch 长序列 SM 利用率。
4. **Day 7：W4A16 / FP8 权重量化或 2-GPU Tensor Parallelism** —— 突破 17.78 ms（83%）BF16 权重访存天花板。

---

## 十、 30 个高质量面试问题与参考答案

### 模块 A：调度与内存管理（Q1–Q8）

#### Q1. 为什么选择 Token-level Paging（`page_size=1`）而不是 vLLM 默认的 `block_size=16`？
* **面试官为什么问**：考察对分页粒度在碎片、页表体积、前缀复用与访存合并之间权衡的理解。
* **简洁回答**：`page_size=1` 零内部碎片，且能与 RadixTree 任意长度前缀无缝匹配；代价是页表更大、访存非连续性更强。
* **深入技术解释**：Block-level（16）每个序列末尾平均浪费 8 个 token，且前缀命中必须按 16-token 边界对齐；Token-level 彻底消除内部碎片，让 RadixTree 节点分裂可在任意 token 处发生。缺点是 `page_table` 索引量放大 16×，且相邻逻辑 token 可能落在完全不相邻的物理地址，但因为单个 token 的 K/V 向量本身是 `head_dim=128` 连续内存（BF16 为 256B，INT8 为 128B，刚好对齐 GPU 128B 缓存行），单 token 内依然是完全合并访存。
* **对应源码位置**：[minisgl/memory/kv_cache.py](../minisgl/memory/kv_cache.py)、[minisgl/memory/page_table.py](../minisgl/memory/page_table.py)。
* **相关实验依据**：`BLOCK_N=64, num_warps=4` 下 Token-level Triton PagedAttention 仍跑出 **830.1 GB/s**（RTX 4090 1008 GB/s 峰值的 82.4%）。
* **可能出现的连续追问**：当 Context 达到 128K 时 `page_table` 显存和 L2 缓存占用会怎样？生产级 SGLang 为什么后来也支持了 `page_size > 1`？

#### Q2. 为什么必须把空闲槽位表从 Python `deque` 重构为常驻 GPU 的 1D `int32` 栈？
* **面试官为什么问**：考察是否真正理解 CPU-GPU 交互开销和零同步调度。
* **简洁回答**：消除每步 Python 循环弹出和 `list -> GPU Tensor` 的 H2D 拷贝，使分配与释放变成 O(1) GPU 切片操作。
* **深入技术解释**：旧版 `alloc(B)` 每次在 Python 中 `popleft()` 构造 list 再 `torch.tensor(..., device="cuda")` 触发一次 H2D 拷贝；释放时如果传 GPU tensor 还要 `.cpu().tolist()` 触发 D2H 同步。重构为 GPU 常驻 `int32` 栈 + CPU `int` 栈顶指针 `_free_top` 后，分配是纯 GPU 切片 `clone()`，释放（无 RadixCache 时）是纯 GPU `copy_()`，全程零 CPU-GPU 同步。
* **对应源码位置**：[minisgl/memory/kv_cache.py](../minisgl/memory/kv_cache.py) `PagedKVCachePool.alloc / free`。
* **相关实验依据**：Phase 2 Profiling 显示优化后 `cudaMemcpyAsync` 仅剩必要输入/采样拷贝，调度 CPU 开销压至毫秒以下。
* **可能出现的连续追问**：GPU 栈如何防止 double-free？在开启 RadixCache 时为什么退休节点仍然要 D2H 读回槽位列表？如何消除？

#### Q3. 详细讲讲你在 Phase 1 发现的 `Scheduler._schedule_prefill` 前缀驱逐竞态 Bug。
* **面试官为什么问**：考察并发/状态机边界思考和真实的系统排错能力。
* **简洁回答**：旧代码先 `match_prefix` 再 `_ensure_kv_capacity` 最后才 `inc_lock_ref`，导致容量不足时 `evict()` 把刚命中的前缀驱逐掉，造成同一请求内槽位碰撞。
* **深入技术解释**：当池中剩余空闲槽位不够新请求后缀使用时，`_ensure_kv_capacity` 触发 `RadixCache.evict()`。由于刚命中的 `prefix_node` 尚未 `inc_lock_ref`（`lock_ref == 0`），如果它恰好是 LRU 最老叶子，就会被直接释放回 `kv_pool`，紧接着 `kv_pool.alloc(need_tokens)` 又把这些槽位分给同一请求的后缀，导致 `page_table` 中出现 `[4, 3, 2, 1, 3, 2, 1]` 这种致命槽位别名。修复方式是命中后立刻 `inc_lock_ref`，容量不足延期或 OOM 时对称 `dec_lock_ref` 回滚。
* **对应源码位置**：[minisgl/scheduler/scheduler.py](../minisgl/scheduler/scheduler.py)、[tests/test_phase1_regressions.py](../tests/test_phase1_regressions.py)。
* **相关实验依据**：两个回归用例在旧代码 100% 失败并打印出碰撞页表，修复后全部通过且 0 槽位泄漏。
* **可能出现的连续追问**：如果同一批 Prefill 里连续准入 2 个请求都命中了同一前缀，第二个请求容量不够延期，第一个请求会不会受影响？

#### Q4. 为什么 RadixCache 匹配前缀时传的是 `full_tokens[:-1]` 而不是 `full_tokens`？
* **面试官为什么问**：考察对自回归推理首 Token logits 产生机制的理解。
* **简洁回答**：强制至少保留最后 1 个 Prompt Token 未命中，确保模型至少跑 1 步 Prefill 产出生成第 1 个 Token 所需的 logits。
* **深入技术解释**：KV Cache 只缓存了历史 Token 的 K/V，并不缓存最后一步的 `logits`。如果 100% 命中整个 Prompt（`extend_len == 0`），模型没有输入 token 就无法计算下一个 token 的概率分布。直接用 `match_prefix(full_tokens[:-1])` 既保证 `extend_len >= 1`，又让返回的 `prefix_node` 与 `matched_slots` 严格一一对应，不需要事后截断 `matched_slots[:-1]` 导致与 `prefix_node` 脱节。
* **对应源码位置**：[minisgl/scheduler/scheduler.py](../minisgl/scheduler/scheduler.py) `_schedule_prefill`。
* **相关实验依据**：`test_scheduler_full_prompt_cache_hit_keeps_one_uncached_token` 与 `test_e2e_engine_continuous_batching_and_radix_cache_matches_hf` 均验证 100% 命中场景下 `cached_prefix_tokens == prompt_len - 1` 且与 HF 逐 token 一致。
* **可能出现的连续追问**：如果把最后一个 token 的 logits 也缓存起来可行吗？代价是什么？（vocab_size=151,936 × 2B = 300 KB，比整个 KV Cache 还大！）

#### Q5. 请求结束插入 RadixCache 时，为什么传入的是 `req.all_token_ids[:-1]`？
* **面试官为什么问**：检验是否真的写过调度器与 KV 长度对齐逻辑。
* **简洁回答**：最后采样出的那个 token 还没有送进模型做前向计算，因此 KV Cache 中没有它的槽位，`kv_len == len(all_token_ids) - 1`。
* **深入技术解释**：Prefill 处理了 `L_p` 个 token（写入 `L_p` 个槽位）并采样出第 1 个输出 token；每步 Decode 输入上一步采样的 token（写入 1 个槽位）并采样出下一个 token。因此任意时刻已写入 KV 的 token 数总是比 `all_token_ids` 少 1。
* **对应源码位置**：[minisgl/scheduler/scheduler.py](../minisgl/scheduler/scheduler.py) `update_after_step` & `_preempt_one_running`。
* **相关实验依据**：所有 E2E 测试结束驱逐后 `kv_pool.available_size() == max_total_tokens`（0 槽位泄漏）。
* **可能出现的连续追问**：如果是因为 `EOS` 提前结束，那个 EOS token 的 KV 需要算吗？（不需要，推理已终止。）

#### Q6. 两个并发请求生成了相同前缀，先后结束写入 `RadixCache` 会发生什么？如何防止显存泄漏？
* **面试官为什么问**：考察 RadixTree 并发语义和资源所有权管理。
* **简洁回答**：后结束的请求在 `insert()` 沿树下行时，发现某些位置树中已有不同物理槽位，必须立即把自身重复分配的新槽位 `free()` 回 `kv_pool`。
* **深入技术解释**：并发请求 A、B 在 Prefill 时都未命中某段前缀，各自向 `kv_pool` 分配了独立物理槽位 `s_a` 和 `s_b`。A 先结束把 `s_a` 挂入树中；B 后结束调用 `insert()` 时，若直接覆盖或忽略 `s_b` 都会造成泄漏或踩踏。我们在 `insert()` 中逐槽位比对 `caller_slot != existing_slot`，仅释放重复的新槽位（绝不误释共享的旧槽位）。
* **对应源码位置**：[minisgl/memory/radix_cache.py](../minisgl/memory/radix_cache.py) `RadixCache.insert`。
* **相关实验依据**：`test_concurrent_duplicate_insert_frees_duplicate_slots` 验证后插入请求释放全部 3 个重复槽位。
* **可能出现的连续追问**：为什么不能在 B 结束时把树里的旧槽位替换成 B 的新槽位？（因为可能有正在运行的请求 C 已经锁定并正在读取旧槽位！）

#### Q7. 内存不足触发抢占（Preemption）时，为什么选择抢占队尾请求？抢占后有哪些状态必须清理？
* **面试官为什么问**：考察抢占策略与状态恢复的完整性。
* **简洁回答**：抢占最新准入的队尾请求（LIFO）重算代价最低且避免饥饿；必须释放其独占 KV 槽位、解锁 `prefix_node`、归还 `StaticPageTable` 行号并放回 `waiting_queue` 队首。
* **深入技术解释**：最早进入的请求已经生成了大量 token，抢占它重算成本高且容易导致长请求饿死。抢占时特别要注意：如果开启了 RadixCache，只能释放 `page_table[idx, prefix_len : kv_len]`（独占部分），绝不能释放 `0 : prefix_len`（归 RadixCache 所有，只需 `dec_lock_ref`）。恢复时通过 `req.all_token_ids` 对“原始 Prompt + 已生成 Token”一起重新 Prefill，不丢失已生成进度。
* **对应源码位置**：[minisgl/scheduler/scheduler.py](../minisgl/scheduler/scheduler.py) `_preempt_one_running`。
* **相关实验依据**：`test_scheduler_preemption_under_tight_kv_budget` 在 8 槽位极限预算下验证双请求抢占、恢复完成且 0 泄漏。
* **可能出现的连续追问**：Recompute（重算）和 Swap（换出到 CPU 内存）两种抢占策略在什么场景下各自更优？

#### Q8. Prefill-first 调度有什么缺陷？Chunked Prefill 怎么解决它？
* **面试官为什么问**：考察对 TTFT vs TPOT 权衡与现代调度演进的理解。
* **简洁回答**：Prefill-first 在遇到长 Prompt 时会完全阻塞正在 Decode 的请求，导致 TPOT 出现几百毫秒的毛刺（Generation Stall）；Chunked Prefill 将长 Prompt 切分为固定 Token 预算（如 512）与 Decode 请求混批执行。
* **深入技术解释**：Prefill 是 Compute-bound，Decode 是 Memory-bound。Chunked Prefill 让每步既包含少量 Prefill token（打满 Tensor Core）又包含正在 Decode 的请求（顺带分摊权重读取开销），显著平滑 TPOT 尾延迟（P99）。
* **对应源码位置**：[minisgl/scheduler/scheduler.py](../minisgl/scheduler/scheduler.py) `get_next_batch`、[minisgl/core/batch.py](../minisgl/core/batch.py)（已预留 `ForwardMode.MIXED`）。
* **相关实验依据**：`Qwen3-8B` `B=8, L≈280` 单步 Prefill 耗时 372 ms，是单步 Decode（22 ms）的 17 倍。
* **可能出现的连续追问**：Chunked Prefill 混批后还能直接复用纯 Decode 的 CUDA Graph 吗？为什么？

---

### 模块 B：CUDA Graph 与 Profiling（Q9–Q15）

#### Q9. 为什么我们的 Baseline 推理中 GPU 利用率只有 19.15%？你怎么证明不是算子慢而是 CPU 拖慢的？
* **面试官为什么问**：考察是否具备科学 Profiling 能力，能否用数据说话。
* **简洁回答**：解析真实 5 步 Chrome Trace 并对 CUDA Stream 区间求并集，发现 GPU 实际仅忙了 29.59 ms，其余 124.91 ms（80.85%）全是空泡，根因是 576 次 `.item()` 同步和 4,045 次 `cudaLaunchKernel`。
* **深入技术解释**：很多人误以为看总时间或 Trace 文件大小就能定位瓶颈。正确做法是合并所有 GPU Kernel 的时间区间得到 True GPU Busy Time，与 Wall-Clock 作差得出 Idle Gap；再关联 `cuda_runtime` 中的 `cudaStreamSynchronize`（581 次/步）与 `cpu_op` 中的 `aten::_local_scalar_dense`（576 次/步），精准锁定 [minisgl/attention/base.py](../minisgl/attention/base.py) 中的 36×8×2 次 `.item()`。
* **对应源码位置**：[scripts/analyze_traces.py](../scripts/analyze_traces.py)、[docs/profiling.md](profiling.md)。
* **相关实验依据**：优化后 GPU 利用率 19.15% → 83.67%，Idle Gap 124.91 ms → 4.18 ms。
* **可能出现的连续追问**：为什么 `cudaLaunchKernel` 在优化前高达 4,045 次/步，优化后却变成 4 次 + 1 次 `cudaGraphLaunch`？那剩下的 4 次是什么？

#### Q10. CUDA Graph 捕获有哪些硬性约束？你的代码是如何满足这些约束的？
* **面试官为什么问**：考察 CUDA Graph 实战踩坑经验。
* **简洁回答**：捕获期间禁止 CPU-GPU 同步（`.item()`）、禁止动态显存地址变化、禁止依赖运行时数值的 Python 控制流。我们通过固定地址 `StaticPageTable`、静态输入/输出缓冲原地 `copy_`、分档捕获 + Dummy Padding 和全 GPU 指针驱动的 Triton Kernel 满足了全部约束。
* **深入技术解释**：CUDA Graph 录制的是固定虚拟地址的 Kernel 参数与拓扑结构。若重放时换了新 Tensor 地址，Graph 仍会去读旧地址；若 Batch Size 变化，Graph 无法动态改 Grid 维度。因此我们预分配 `[max_bs]` 静态缓冲、对 `[1, 2, 4, 8, 16, 32]` 分档并共享同一个 `graph.pool()` 节省显存。
* **对应源码位置**：[minisgl/engine/cuda_graph_runner.py](../minisgl/engine/cuda_graph_runner.py)。
* **相关实验依据**：`test_cuda_graph_decode_matches_eager_on_qwen3_0_6b` 验证 `actual_bs=3` 补齐到 `graph_bs=4` 与 Eager 100% 逐 token 一致。
* **可能出现的连续追问**：为什么捕获顺序要从最大档位 `reversed(self.capture_bs)` 开始？（为了让共享的 `_graph_pool` 按最大峰值一次性分配好显存池，避免小档位建池后大档位重新扩容！）

#### Q11. CUDA Graph Padding 时，为什么要专门预留 `dummy_row` 和 `dummy_slot = 0`？直接填 0 不行吗？
* **面试官为什么问**：考察对 Padding 副作用（写脏数据 / 越界 / NaN）的防错意识。
* **简洁回答**：Padding 请求在 Graph 重放时依然会真实执行 `store_kv` 写入和 `paged_attention` 读取；如果不隔离 `dummy_slot=0`，Padding 写入会直接覆盖 0 号活跃请求的真实 KV Cache！
* **深入技术解释**：GPU 并不知道哪些行是 Padding。如果 `out_cache_loc` 填 0 而 0 号槽位又分给了真实请求，Padding 产生的垃圾 K/V 就会写脏真实请求；如果 `seq_lens` 填 0，Online Softmax 会除以 0 产生 NaN（虽然我们后来也加了 NaN 防护）。因此我们把物理槽位 `0` 和页表最后一行 `max_num_reqs` 永久隔离给 Padding，且 `k_buffer[0]/v_buffer[0]` 零初始化、`scale[0]=1.0`、`seq_len=1`，保证读写完全无副作用且结果有限。
* **对应源码位置**：[minisgl/memory/kv_cache.py](../minisgl/memory/kv_cache.py)、[minisgl/memory/page_table.py](../minisgl/memory/page_table.py)、[minisgl/engine/cuda_graph_runner.py](../minisgl/engine/cuda_graph_runner.py)。
* **相关实验依据**：`test_double_free_and_out_of_bounds_rejected` 显式禁止释放 `slot 0`，确保其永不进入真实分配池。
* **可能出现的连续追问**：如果多个 Padding 行同时往 `dummy_slot=0` 写 K/V，会有数据竞争吗？这会导致什么问题吗？（有写写竞争，但没有任何真实请求会读取 `slot 0`，且 Padding 行的输出 logits 在 `output_logits[:actual_bs]` 被直接丢弃，因此语义安全。）

#### Q12. 开启 CUDA Graph 后，为什么 Trace 里仍然有 4.18 ms/step（16.3%）的 GPU Idle Gap？
* **面试官为什么问**：考察对系统端到端流水线的洞察力，看你是否知道下一步怎么优化。
* **简洁回答**：因为当前是同步调度循环，每步 `Sampler.forward()` 末尾的 `logits.argmax().tolist()` 阻塞 CPU 等待整张 Graph 跑完，之后 CPU 才开始准备下一轮 Batch 和 `copy_`。
* **深入技术解释**：Trace 中 `cudaMemcpyAsync` 在 CPU 侧阻塞等待了 21.39 ms，正是等待 Graph 执行完毕把采样结果拷回 CPU；随后 CPU 执行 `update_after_step`、`get_next_batch`、新 Tensor 构造与 `copy_`，这段时间 GPU 完全空转。SGLang 的解法是 **Zero-Overhead Scheduler**（CPU 提前 1 步发射下一轮 Graph，利用上一个 token 的 GPU 地址直接做输入，把 CPU 调度隐藏在 21 ms 的 GPU 计算之下）。
* **对应源码位置**：[minisgl/layers/sampler.py](../minisgl/layers/sampler.py)、[minisgl/engine/engine.py](../minisgl/engine/engine.py)。
* **相关实验依据**：[docs/profiling.md](profiling.md) 中 `optimized` Trace 显示 `gpu_idle = 4.18 ms/step`，`cudaMemcpyAsync = 21.39 ms/step`。
* **可能出现的连续追问**：如果提前 1 步发射，怎么处理本步恰好触发 `EOS` 结束的请求？

#### Q13. 优化后 GPU Busy 时间里 GEMM 占 83.0%（17.78 ms），为什么说它已经接近 RTX 4090 的物理极限？
* **面试官为什么问**：考察 Roofline 模型与硬件第一性原理计算能力。
* **简洁回答**：`Qwen3-8B` BF16 权重约 16.38 GiB（17.59 GB），RTX 4090 GDDR6X 理论峰值带宽 1008 GB/s，光读一遍权重至少需要 `17.59 / 1008 = 17.45 ms`（16.38 GiB 按 1024 换算约 16.3–17.4 ms），实测 17.78 ms 已达 >90% 硬件带宽效率。
* **深入技术解释**：`B=8` 时 GEMM 的算术强度极低（`8 FLOPs/Byte` 级别），远低于 RTX 4090 的拐点（`~165–330 FLOPs/Byte`），属于纯 Memory-bandwidth-bound。因此在不压缩权重字节数（W4A16/FP8）或增加单步复用率（更大 Batch / 投机解码）的前提下，任何软件优化都不可能把 17.78 ms 压到 16 ms 以下。
* **对应源码位置**：[docs/profiling.md](profiling.md)、[docs/benchmark.md](benchmark.md)。
* **相关实验依据**：Trace 实测 GEMM = 17.782 ms/step（83.0% GPU Busy）。
* **可能出现的连续追问**：如果把 Batch Size 从 8 提升到 128，GEMM 耗时会翻 16 倍吗？（不会！在进入 Compute-bound 拐点前，读权重时间几乎不变，吞吐近似线性增长。）

#### Q14. 优化后 `Norm / RoPE / Elementwise` 仍占 12.3%（2.63 ms/step，1,919 次 Kernel），为什么会有这么多小 Kernel？
* **面试官为什么问**：考察算子融合（Kernel Fusion）意识。
* **简洁回答**：36 层中每层有 `input_layernorm`、`post_attention_layernorm`、`q_norm`、`k_norm`、`RoPE`、`residual add`、`SwiGLU`，PyTorch Eager 会把每个操作拆成 5–10 个独立 Elementwise Kernel，反复读写中间激活。
* **深入技术解释**：例如 `RMSNorm` 内部 `to(fp32) -> pow -> mean -> rsqrt -> mul -> to(bf16) -> mul(weight)` 在未融合时会发射多个小 Kernel，即使包进 CUDA Graph 消除了 Launch 开销，仍然多花了好几倍的 HBM/GDDR6X 读写流量。用 Triton 写 `fused_add_rmsnorm` 和 `fused_qknorm_rope` 可直接把 1,919 次压缩到 ~200 次以内，省下 1.5–2 ms。
* **对应源码位置**：[minisgl/layers/norm.py](../minisgl/layers/norm.py)、[minisgl/layers/rotary.py](../minisgl/layers/rotary.py)。
* **相关实验依据**：Phase 2 Profiling 显示 `Norm / RoPE / Elementwise` 占 2.631 ms/step，1,919 kernels/step。
* **可能出现的连续追问**：为什么 `RMSNorm` 必须转 `fp32` 算方差再转回 `bf16`？

#### Q15. 为什么不能用 Chrome Trace 文件大小（66 MB → 11 MB）来证明性能提升？
* **面试官为什么问**：考察严谨的工程方法论。
* **简洁回答**：Trace 文件大小只反映记录的事件条数（例如 CUDA Graph 把 4,000 个事件折叠成 1 个 `cudaGraphLaunch`），与真实端到端延迟或 GPU 算力利用率没有必然因果关系。
* **深入技术解释**：即便一个极慢的单个 Kernel 跑 10 秒，它的 Trace 文件也只有几 KB。评估性能必须用合并后的 CUDA Stream 时间线计算 True GPU Active Time、Idle Gap 和无 Profiler 干扰下的实测 TPOT / 吞吐。
* **对应源码位置**：[scripts/analyze_traces.py](../scripts/analyze_traces.py) `merge_intervals()`。
* **相关实验依据**：本报告中所有加速比均来自无 Profiler 的 CUDA Event / Wall-Clock 实测（100.94 ms → 22.11 ms）和 Stream 并集分析（19.15% → 83.67%）。
* **可能出现的连续追问**：PyTorch Profiler 本身引入了多少额外开销？（从 Baseline 100.94 ms → 154.50 ms 可见 Profiler 在 Eager 高频小算子下引入 ~53% 开销，而 CUDA Graph 下仅 22.11 → 25.60 ms。）

---

### 模块 C：INT8 KV Cache 量化与收益边界（Q16–Q23）

#### Q16. 你为什么选 Per-token-head 对称 INT8，而不是 Per-tensor 或 Per-channel？
* **面试官为什么问**：考察量化粒度决策是否基于数据与系统约束。
* **简洁回答**：实测 `Qwen3-8B` Layer 17 V 存在 18× Head 离群值（Per-tensor 余弦相似度跌至 0.986），而 Per-token-head 全层达 0.9997–0.99997，且天然支持自回归流式在线写入、元数据开销仅 1.56%。
* **深入技术解释**：Per-head 或 Per-channel（跨 token 维求极值）需要知道未来所有 token 的范围，在自回归 Decode 每步新增 1 个 token 时无法直接在线更新（除非引入校准集做静态量化或按组做 KIVI 式分块重算）。Per-token-head 对每个新 token 的每个 KV head 独立求 `max(|x|)/127`，一步算完立刻写入，零历史重算，且与 `paged_attention_decode_kernel` 按 `head_dim` 读入的访存模式完美匹配。
* **对应源码位置**：[scripts/profile_kv_outliers.py](../scripts/profile_kv_outliers.py)、[minisgl/kernels/kv_quant.py](../minisgl/kernels/kv_quant.py)。
* **相关实验依据**：[reports/kv_outlier_profile.json](../reports/kv_outlier_profile.json)（Layer 17 V: Per-tensor 0.986255 → Per-token-head 0.999961）。
* **可能出现的连续追问**：K 和 V 的离群值分布特征有什么不同？（实测 K 在 Channel 维比值高达 137×，V 在 Head 维达 18×；KIVI 论文提出 K 按 Channel、V 按 Token 量化，为什么我们没有采用 K-per-channel？）

#### Q17. 为什么严禁在 Attention 前把 INT8 KV Buffer 全量反量化回 BF16 写回 HBM？
* **面试官为什么问**：识破“伪量化”（Fake Quantization）的关键问题。
* **简洁回答**：一旦写回 HBM，不仅显存峰值暴涨回 BF16（失去 2× 容量优势），而且总访存流量反而变成 `读 INT8 + 写 BF16 + 读 BF16 = 2.5× BF16`，速度必然比纯 BF16 更慢！
* **深入技术解释**：Decode Attention 是极度 Memory-bound 的算子，算术强度只有 `~1–4 FLOPs/Byte`。INT8 KV Cache 提速的唯一途径是减少从 GDDR6X/HBM 到芯片 SRAM 的字节传输量，并在片上寄存器里用廉价的闲置 ALU 完成 `int8 -> fp32 * scale` 反量化。
* **对应源码位置**：[minisgl/kernels/paged_attention.py](../minisgl/kernels/paged_attention.py) `paged_attention_decode_kernel`（`IS_INT8` 分支）。
* **相关实验依据**：`B=16, L=1024` 单算子实测 INT8（72.65 µs）比 BF16（80.84 µs）快 11.3%，且显存严格保持 73.1 KiB/tok。
* **可能出现的连续追问**：Prefill 命中 RadixCache 前缀（`prefix_len > 0`）时，你怎么保证也不做全量反量化？（通过 `paged_attention_prefill_kernel` 同样在片上反量化！）

#### Q18. 为什么 `Qwen3-8B` 在 `B=8, L≈340` 时，INT8 仅比 BF16 快 1.16%（22.37 → 22.11 ms）？
* **面试官为什么问**：最核心的系统判断力问题，考察能否用量化物理模型解释反直觉现象。
* **简洁回答**：此时总活跃 KV 仅 `8 × 340 = 2,720` tokens（0.40 GB），只占单步总访存量（权重 17.59 GB + KV 0.40 GB）的 **2.2%**；由阿姆达尔定律，把 2.2% 减半理论上限也只有 ~1.1%。
* **深入技术解释**：经计算，`Qwen3-8B`（GQA 4:1）BF16 KV 访存追平 17.59 GB 权重的精确交叉点是 **`B × L = 119,275` tokens**。在 24 GB RTX 4090 上可用 KV 预算仅 ~5 GiB，BF16 最多装 ~36K tokens，根本达不到 119K 交叉点；因此 **4090 上 INT8 的核心价值是 1.97× 容量（让 BF16 OOM 的 `B=16, L=4096` 等高并发负载得以运行），而不是短序列延迟**。
* **对应源码位置**：[scripts/analyze_int8_boundary.py](../scripts/analyze_int8_boundary.py)、[docs/benchmark.md](benchmark.md)。
* **相关实验依据**：校准模型预测 `22.24 vs 22.19 ms`，与实测 `22.37 vs 22.11 ms` 误差 < 0.6%。
* **可能出现的连续追问**：如果把模型权重也量化成 W4A16（4.5 GB），交叉点会怎么变？（交叉点立刻降 4× 到 ~30K tokens，INT8 KV Cache 的端到端延迟收益会立刻变得非常显著！）

#### Q19. 为什么 `BLOCK_N=32` 时，INT8 算子反而比 BF16 慢 13.5%（100.51 µs vs 88.58 µs）？
* **面试官为什么问**：考察是否理解访存节省与反量化计算开销的博弈。
* **简洁回答**：`BLOCK_N=32` 时迭代步数多一倍，INT8 每次循环额外引入的 `k_scale/v_scale` 加载和 `int8 -> fp32 * scale` 指令开销超过了该小块省下的访存时间。
* **深入技术解释**：在 RTX 4090 上，FP32 ALU 吞吐远低于 BF16 Tensor Core，且 `int8` 拆包转为 `fp32` 需要额外的字节解包与类型转换指令（PRMT/I2F）。当 `BLOCK_N` 增大到 64 时，页表加载与循环控制开销被更好摊薄，INT8 的 2× 带宽优势才彻底胜出（72.65 µs vs 80.84 µs）。
* **对应源码位置**：[minisgl/kernels/paged_attention.py](../minisgl/kernels/paged_attention.py)、[docs/benchmark.md](benchmark.md)。
* **相关实验依据**：Phase 5 超参扫描实测表（9 组配置完整对比）。
* **可能出现的连续追问**：为什么不用 `tl.dot` 走 Tensor Core 算 Decode Attention？（Decode `M=1`，GQA 4:1 时最多把 4 个 Q head 拼成 `M=4`，依然远小于 Tensor Core 最小 `M=16` 矩阵块，会浪费 75% 算力；当 GQA 达到 8:1 或 16:1 时 `M=16` 才适合走 `tl.dot`！）

#### Q20. 端到端生成对比中，为什么 `INT8 + Triton` 相比 `BF16 Baseline` 的 32-token 匹配率（80.36%）甚至略高于 `BF16 + Triton`（75.45%）？
* **面试官为什么问**：考察对浮点非结合律和评测方法学的理解。
* **简洁回答**：因为主要差异来自 Triton Online Softmax 与 cuDNN SDPA 不同的浮点归约顺序在开放续写尾部触发了 1 ULP 的 Top-1 翻转，而非 INT8 量化退化；两者在 7 条任务上事实准确率均为 100%。
* **深入技术解释**：Greedy decoding 是不连续的 `argmax` 算子：当第 1 名和第 2 名候选 token 的 logits 仅差 0.01 时，任何 1 ULP 的数值扰动都会让后续整个自回归分支完全分叉。因此评估量化精度不能只看 Greedy 32-token 字符串一致率，必须结合**单算子余弦相似度（0.999958）**、**教师强制（Teacher-forced）KL 散度**与**标准数据集 ΔPPL**，并且要以 `BF16 Triton` 为中介剥离“算子实现差异”和“纯量化误差”。
* **对应源码位置**：[scripts/eval_precision_ppl.py](../scripts/eval_precision_ppl.py)、[reports/qwen3_8b_benchmark_results.json](../reports/qwen3_8b_benchmark_results.json)。
* **相关实验依据**：7 条短/长 QA 事实准确率 7/7，单算子余弦相似度 BF16=0.999999 / INT8=0.999958。
* **可能出现的连续追问**：如果在 `temp=0.7` 的采样场景下，INT8 量化误差对输出分布的影响怎么衡量？（用 KL 散度 `KL(P_bf16 || P_int8)` 与下游 Benchmark 准确率。）

#### Q21. 为什么在 FP16 存储 Scale 时，`clamp(min=1e-8)` 是一个隐蔽 Bug？
* **面试官为什么问**：考察对 IEEE 754 浮点格式（FP16 / BF16 / FP8）的底层掌握。
* **简洁回答**：FP16 最小正非规格化数是 $2^{-24} \approx 5.96 \times 10^{-8}$，把 scale 截断到 `1e-8` 转 FP16 后直接下溢为 `0.0`，导致反量化全零或除零风险。
* **深入技术解释**：FP16 只有 5 位指数位（bias=15），最小规格化数 $6.10 \times 10^{-5}$，最小非规格化数 $5.96 \times 10^{-8}$。我们在 Phase 1 回归测试中用全零和 `1e-6` 向量直接复现了 `tensor([[0., 0.]], dtype=torch.float16)`，随后将下限修正为 `1e-5`。
* **对应源码位置**：[minisgl/kernels/kv_quant.py](../minisgl/kernels/kv_quant.py)、[tests/test_phase1_regressions.py](../tests/test_phase1_regressions.py)。
* **相关实验依据**：`test_bug3_int8_fp16_scale_never_underflows_to_zero` 修复前 FAIL、修复后 PASS。
* **可能出现的连续追问**：为什么 BF16 没有这个 `1e-8` 下溢问题？（BF16 有 8 位指数位，范围与 FP32 相同，最小规格化数 $1.18 \times 10^{-38}$，但尾数只有 7 位精度较差。）

#### Q22. 为什么对称量化映射到 `[-127, 127]` 而不是 `[-128, 127]`？
* **面试官为什么问**：考察量化细节理解。
* **简洁回答**：保持零点严格对称（`-x` 量化为 `-q`），避免 `-128` 处的不对称截断偏差，且无需额外存储 `zero_point`（零点为 0，反量化仅需 1 次乘法 `q * scale`）。
* **深入技术解释**：非对称量化（`uint8` + `scale` + `zero_point`）虽然对偏态分布利用率略高，但每个 `(token, head)` 需多存 1 个 `zero_point` 且反量化多一次减法，而 Post-RoPE 的 K/V 分布近似零均值对称，对称量化性价比最高。
* **对应源码位置**：[minisgl/kernels/kv_quant.py](../minisgl/kernels/kv_quant.py)。
* **相关实验依据**：对称 Per-token-head INT8 在 `Qwen3-8B` 全层已达 0.9997–0.99997 余弦相似度。
* **可能出现的连续追问**：什么场景下非对称量化（如 INT4 KV Cache）会明显优于对称量化？

#### Q23. RTX 4090 的实验结论能直接推广到 H100 / H20 吗？差异在哪？
* **面试官为什么问**：考察对不同 GPU 架构（消费级 Ada vs 数据中心 Hopper）的硬件直觉。
* **简洁回答**：不能机械照搬。H100（80 GB / 3.35 TB/s）和 H20（96 GB / 4.0 TB/s）显存是 4090 的 3.3–4×，能让 8B 模型的活跃 Token 真正跨越 119K 交叉点，使 INT8 同时兑现容量和显著的端到端延迟收益；但 H20 的计算/带宽比更低，需注意反量化 ALU 开销。
* **深入技术解释**：RTX 4090 使用 GDDR6X（1008 GB/s, 24 GB），8B 权重已占去 16.4 GB，留给 KV 的空间有限；而在 H100/H20 上 KV 预算可达 60–75 GB，高并发长上下文下 KV 访存占比突破 60%–80%。此外 Hopper 原生支持 FP8（E4M3）硬件指令和 TMA 异步拷贝，生产中在 H100/H20 上往往优先采用 FP8 KV Cache 替代 INT8。
* **对应源码位置**：[docs/benchmark.md](benchmark.md) 第二节。
* **相关实验依据**：基于公开硬件规格与 [scripts/analyze_int8_boundary.py](../scripts/analyze_int8_boundary.py) 的物理模型分析（明确声明非 H100/H20 实测）。
* **可能出现的连续追问**：为什么 FP8 E4M3 在 Hopper 上通常比 INT8 更受欢迎？

---

### 模块 D：Triton 算子与模型细节（Q24–Q30）

#### Q24. 解释一下 Online Softmax 在 PagedAttention 里是怎么做到单遍扫描且数值稳定的？
* **面试官为什么问**：FlashAttention / PagedAttention 的核心数学基石。
* **简洁回答**：维护当前全局最大值 $m_i$、归一化分母 $l_i$ 和未归一化分子累加器 $\text{acc}$，每读入一个 `BLOCK_N` 块就用修正因子 $\alpha = e^{m_i - m_{ij}}$ 动态重缩放历史 $l_i$ 和 $\text{acc}$，最后统一除以 $l_i$。
* **深入技术解释**：标准 Softmax 需要先扫一遍算完所有 $QK^T$ 存回 HBM 再求 `max` 和 `sum`，访存 $O(N)$ 写回巨大。Online Softmax 只需在寄存器中存标量 `m_i, l_i` 和 `[HEAD_DIM]` 向量 `acc`，全程不落盘中间注意力矩阵。此外我们在 Phase 1 补上了 `m_ij == -inf` 和 `l_i == 0` 的 NaN 防护。
* **对应源码位置**：[minisgl/kernels/paged_attention.py](../minisgl/kernels/paged_attention.py)。
* **相关实验依据**：单算子 BF16 余弦相似度 0.999999（与 FP32 Reference 几乎无损）。
* **可能出现的连续追问**：为什么 `l_i` 和 `acc` 必须用 `float32` 累加而不能用 `bfloat16`？

#### Q25. 为什么你在 Phase 5 实现了 Split-KV（`paged_attention_decode_splitk`）？它适用于什么条件？
* **面试官为什么问**：考察 GPU SM 占用率（Occupancy / Wave Quantization）分析能力。
* **简洁回答**：当 `B × num_q_heads` 小于 GPU 的 SM 数（例如 `B=1, Hq=32` 在 128-SM 的 4090 上仅占 25% SM）且 `seq_len` 较长时，沿序列维切分 `NUM_SPLITS` 个 CTA 可瞬间打满全部 SM，再用 Stage 2 按 LSE 归约。
* **深入技术解释**：标准 Kernel 每个 CTA 负责一条序列的一个 Head，小 Batch 长序列时绝大多数 SM 处于闲置状态。Split-KV 把长序列切给 8 个 CTA 并行读 GDDR6X，大幅拉高总并发访存请求数（Memory-Level Parallelism）；但在大 Batch（如 `B=16, Hq=32 -> 512 CTAs` 已远超 128 SM）或短序列下，Split-KV 会多出一次 `mid_out/mid_lse` HBM 读写和 Stage 2 Kernel 启动，反而得不偿失。
* **对应源码位置**：[minisgl/kernels/paged_attention.py](../minisgl/kernels/paged_attention.py) `paged_attention_decode_splitk`。
* **相关实验依据**：`B=16` 时标准 Kernel 已达 830.1 GB/s（512 CTAs 饱满），因此 Split-KV 仅应路由给 `B * Hq < num_sms` 且 `seq_len >= 1024` 的场景。
* **可能出现的连续追问**：Split-KV 的 Stage 2 归约公式怎么保证和单遍 Online Softmax 数学完全等价？

#### Q26. 你的 Triton 算子里，GQA（32 Q Heads / 8 KV Heads）是怎么实现的？还有什么进一步优化空间？
* **面试官为什么问**：考察 GQA 访存复用意识。
* **简洁回答**：当前 Grid 为 `(B, num_q_heads)`，通过 `kv_head = q_head // GQA_GROUP` 映射，依靠 L2 Cache 隐式复用同一 KV head；进一步优化可把同组 4 个 Q head 合并进同一个 CTA，在 SRAM/寄存器里显式复用一次加载的 K/V Tile，把 L1/DRAM 读取再降 4×。
* **深入技术解释**：当前实现中，同一 KV head 被 4 个独立的 CTA 各自加载，虽然在 L2 Cache 中有很高命中率，但仍消耗 4× 的 L2 带宽和页表索引指令。若改为 Grid `(B, num_kv_heads)`，每个 CTA 加载 `[GQA_GROUP, HEAD_DIM]` 的 Q 和 `[BLOCK_N, HEAD_DIM]` 的 K/V，就能在寄存器层面 100% 复用 KV，尤其在 `GQA_GROUP >= 8` 时收益巨大。
* **对应源码位置**：[minisgl/kernels/paged_attention.py](../minisgl/kernels/paged_attention.py)。
* **相关实验依据**：`Qwen3-8B` 为 GQA 4:1（32 Q / 8 KV），`BLOCK_N=64, num_warps=4` 下有效带宽 830.1 GB/s 证明 L2 复用已非常有效。
* **可能出现的连续追问**：合并 4 个 Q head 到一个 CTA 会不会导致小 Batch 下 CTA 数量从 32 骤降到 8，反而降低 SM 利用率？（会！所以必须与 Split-KV 组合使用！）

#### Q27. 为什么 `num_warps` 从 4 加到 8 后，Triton Kernel 反而变慢了 30%–73%？
* **面试官为什么问**：考察对 GPU 寄存器文件、SM Occupancy 和 Warp 调度的理解。
* **简洁回答**：每个 SM 的寄存器总量固定（65,536 个 32-bit 寄存器），`num_warps=8` 使单 Block 线程数翻倍，寄存器消耗触发 Occupancy 悬崖（并发 Block 数减半甚至溢出到 Local Memory），反而降低了隐藏访存延迟的能力。
* **深入技术解释**：在我们的 Kernel 中，`acc`、`k_tile`、`v_tile` 都驻留在寄存器中；`num_warps=4`（128 线程）刚好能在一张 SM 上同时驻留多个 Block 交替掩盖 GDDR6X 延迟，而 `num_warps=8` 增加了跨 Warp 归约同步成本且压低了并发度。
* **对应源码位置**：[docs/benchmark.md](benchmark.md) 第三节。
* **相关实验依据**：`BLOCK_N=64` 时，BF16 `warps=4` 为 80.84 µs，`warps=8` 劣化至 105.11 µs；INT8 `warps=4` 为 72.65 µs，`warps=8` 劣化至 126.13 µs。
* **可能出现的连续追问**：如何用 Nsight Compute (`ncu`) 实测验证这个寄存器压力假设？（查看 `launch__registers_per_thread`、`sm__warps_active.avg.pct_of_peak_sustained_active` 和 `l1tex__t_sectors_pipe_lsu_mem_local_op_ld` 局部内存溢出指标。）

#### Q28. Qwen3 架构相比 Llama2/3 有哪些必须注意的实现细节？
* **面试官为什么问**：检验你是不是真的手写并调通了 Qwen3 权重，而不是复制粘贴 Llama 代码。
* **简洁回答**：第一是 **per-head QK-Norm**（在 RoPE 之前对 Q 和 K 的每个 head 做 RMSNorm）；第二是 **`head_dim` 与 `hidden_size // num_heads` 解耦**（例如 `Qwen3-0.6B` `hidden_size=1024, num_heads=16` 但 `head_dim=128`，导致 `q_proj` 输出 2048 而不是 1024）；第三是 `rope_theta = 1,000,000` 在 transformers 5.x 中嵌套在 `rope_parameters` 里。
* **深入技术解释**：如果漏掉 QK-Norm 或把 QK-Norm 放在 RoPE 之后，输出会瞬间乱码；如果按 `hidden_size // num_heads` 推导 `head_dim`，加载 `Qwen3-0.6B` 权重会直接报 shape mismatch。此外 `Qwen3-0.6B` 开启了 `tie_word_embeddings=True`，而 `Qwen3-8B` 为 `False`，加载器必须同时兼容并注意 `named_parameters(remove_duplicate=False)`。
* **对应源码位置**：[minisgl/models/qwen3.py](../minisgl/models/qwen3.py)。
* **相关实验依据**：`tests/test_qwen3_alignment.py` 在 `Qwen3-0.6B` 上 32 步 100% 逐 token 对齐 HF；`Qwen3-8B` 5.34s 加载通过 7/7 QA 评测。
* **可能出现的连续追问**：QK-Norm 放在 RoPE 之前和之后，数学上等价吗？（因为 RoPE 是正交旋转矩阵，不改变向量 L2 范数，若 `q_norm.weight` 全为 1 则等价；但学习到的逐维缩放权重 `q_norm.weight` 不与旋转交换，所以必须严格在 RoPE 之前！）

#### Q29. 你的 `model.to(bfloat16)` 导致 RoPE 掉精度的坑，在生产级推理引擎里通常怎么避免？
* **面试官为什么问**：考察精度调试经验与工程防御习惯。
* **简洁回答**：永远不要对包含位置编码表、量化 Scale 或 Norm 统计量的完整模型笼统调用 `.to(dtype)`；应把 RoPE 的 `inv_freq` / `cos_sin_cache` 显式锁定在 `fp32`（或在 `RotaryEmbedding._apply` 中拦截保护），并在模型构造时按层显式指定参数精度。
* **深入技术解释**：我们在 `Qwen3-0.6B` 对齐中通过逐层 Hook 在 15 分钟内定位出 `embed/norm/q_norm` 误差全为 `0.0`，唯独 `rotary_emb` 误差跳到 `0.234`，直接锁定 `inv_freq` 被 `.to(bfloat16)` 降级。
* **对应源码位置**：[minisgl/layers/rotary.py](../minisgl/layers/rotary.py)、[docs/engineering_retrospective.md](engineering_retrospective.md) 案例 1。
* **相关实验依据**：修复后 `Qwen3-0.6B` 第 25 步分叉彻底消失，32 步 100% 一致。
* **可能出现的连续追问**：除了 RoPE，大模型推理中还有哪些算子绝对不能降到 BF16/FP16 计算？（RMSNorm/LayerNorm 方差归约、Softmax 指数累加、Top-p 累加概率、INT8 Scale 除法。）

#### Q30. 如果要把 Mini-SGLang 扩展到多卡 Tensor Parallelism（比如你机器上的 4× RTX 4090），需要改哪些地方？通信瓶颈在哪里？
* **面试官为什么问**：考察分布式推理全局视野。
* **简洁回答**：模型层已预留 `ColumnParallelLinear`（QKV/Gate/Up 按输出维切分）和 `RowParallelLinear`（O/Down 按输入维切分 + `AllReduce`）；只需在 `Engine` 启动多进程初始化 NCCL、权重加载时按 `tp_rank` 切片、`KVCachePool` 按 `num_kv_heads // tp_size` 分配（已实现）、并确保各卡收到相同的调度决策。
* **深入技术解释**：每层 Transformer 需要 2 次 `AllReduce`（Attention `o_proj` 后与 MLP `down_proj` 后），36 层共 72 次 `AllReduce`。在消费级 RTX 4090（无 NVLink，仅 PCIe 4.0）上，小 Batch Decode 阶段的 PCIe `AllReduce` 延迟很容易吃掉多卡带宽红利；生产中会使用 Custom AllReduce（P2P 共享内存）或结合 CUDA Graph 捕获 NCCL 通信，并配合异步重叠。
* **对应源码位置**：[minisgl/distributed/parallel_state.py](../minisgl/distributed/parallel_state.py)、[minisgl/layers/linear.py](../minisgl/layers/linear.py)、[minisgl/engine/engine.py](../minisgl/engine/engine.py)。
* **相关实验依据**：架构预留阶段已验证 `num_kv_heads // tp_size` 与 `ColumnParallelLinear` / `RowParallelLinear` 的 TP=1 零开销路径。
* **可能出现的连续追问**：当 `tp_size > num_key_value_heads`（例如 8 KV heads 跑 TP=16）时，KV Cache 怎么切分？
