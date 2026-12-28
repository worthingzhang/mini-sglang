# 简历项目描述（AI Infra / LLM 推理优化方向）

> 以下所有数据均 100% 对应项目源码与实测报告（`Qwen/Qwen3-8B` @ RTX 4090 24GB GDDR6X），可直接用于中文技术简历并根据投递岗位做精简。

---

## 版本 A：标准投递版（推荐，4 条高密度量化 Bullet）

**Mini-SGLang：从零实现的高性能 LLM 推理引擎与 INT8 KV Cache 融合优化**（Python / PyTorch / Triton / CUDA Graph）
* **核心架构与前缀复用**：从零实现支持 `Qwen3`（含 per-head QK-Norm、GQA 4:1、RoPE）的推理引擎，包含 Token 级分页显存池、Prefill-first Continuous Batching 调度器（支持抢占恢复）及基于压缩前缀树的 `RadixCache`（引用计数加锁 + LRU 级联驱逐）；修复前缀匹配与驱逐竞态等 5 类核心边界缺陷，与 HuggingFace Greedy Decoding 100% 逐 token 对齐。
* **零同步静态化与分档 CUDA Graph**：通过解析真实 `Qwen3-8B`（`B=8`）PyTorch Profiler Trace，定位 Eager 模式下 **80.85% GPU 空泡**源于 576 次/步 `.item()` 隐式同步与 4,045 次/步 `cudaLaunchKernel`；重构 GPU 常驻 `int32` 空闲栈、固定地址 `StaticPageTable`（预留 `dummy_row`/`dummy_slot=0`）与分档 `CudaGraphRunner`（`[1..32]`），将 GPU 利用率从 **19.15% 提升至 83.67%**，Decode TPOT 从 **100.94 ms 降至 22.11 ms（4.57×）**，端到端吞吐提升 **3.84×**。
* **真实 INT8 KV Cache 与 Triton 融合算子**：针对 `Qwen3-8B` Layer 17 V 存在 18× Head 离群值问题，选定流式友好的 **Per-token-head 对称 INT8**（仅 1.56% FP16 Scale 开销）；编写 `quant_and_store_kv_kernel` 单次融合量化写入与 `paged_attention_decode_kernel` 片上 SRAM/寄存器实时反量化 + Online Softmax（严禁全量写回 GDDR6X），单算子余弦相似度达 **0.999958**，同 2.0 GiB KV 预算下容量扩大 **1.97×**（14,563 → 28,679 tokens），并补充实现两阶段 Split-KV 算子以提升低并发长序列 SM 利用率。
* **Roofline 建模与算子调优**：系统扫描 Triton `BLOCK_N × num_warps` 定位 `(64, 4)` 最优配置（BF16 达 830.1 GB/s / 82.4% 峰值带宽，INT8 单层 72.65 µs 提速 11.3%）；建立 Decode 物理访存模型量化出 `Qwen3-8B` KV 与权重访存交叉点（119K 活跃 tokens），清晰解释短上下文 1.16% 延迟收益与 24 GB 卡上容量优先的工程边界。

---

## 版本 B：精简版（适合一页简历空间紧张时）

**Mini-SGLang：大模型推理引擎与 Triton INT8 KV Cache / CUDA Graph 优化**
* **引擎核心**：手搓 `Qwen3` 推理引擎，实现 Token 级 `PagedKVCachePool`、支持抢占的 Continuous Batching 调度器及 `RadixCache` 前缀复用（含引用计数回滚与 LRU 驱逐），通过与 HF 逐 token 对齐及 29 项单元测试。
* **Profiling 与 CUDA Graph**：基于 `Qwen3-8B` Chrome Trace 定量剖析，消除 576 次/步 `.item()` 同步与 4,045 次/步 Launch 风暴（常驻 GPU `int32` 空闲栈 + 固定地址 `StaticPageTable` + 分档 CUDA Graph），GPU 利用率 **19.15% → 83.67%**，TPOT **100.94 ms → 22.11 ms（4.57×）**，端到端吞吐 **3.84×**。
* **Triton INT8 KV Cache**：实测离群值后落地 Per-token-head INT8 融合写入与片上反量化 PagedAttention（+ Split-KV），单算子余弦相似度 **0.999958**，同显存容量 **1.97×**，并完成 `BLOCK_N × num_warps` 调优与 Decode 访存边界 Roofline 分析。
