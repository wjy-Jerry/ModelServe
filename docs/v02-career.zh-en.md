# ModelServe v0.2 求职材料

## AI Infra

**中文**　在一台主机部署两个 FastAPI 网关，共享一个 RTX 4060 上的 vLLM 推理进程。用 Redis 原子租约控制并发，用 PostgreSQL 持久化模型注册、幂等请求与 token 用量，验证了跨实例限流、网关故障转移和数据库重启后的重放。

**English**　Deployed two FastAPI gateways on one host to serve vLLM on a single RTX 4060. Used Redis leases for shared admission and PostgreSQL for model registration, idempotency and token usage. Verified cross-replica rate limits, gateway failover and durable replay after a database restart.

## LLM Inference

**中文**　在 RTX 4060 上用同源 Qwen 检查点和相同输入 token 序列对照 vLLM、llama.cpp 与 Transformers。使用 CUDA Events 和 PyTorch Profiler 分析 prefill 与 decode。vLLM 的 256 MiB KV 池将四并发实测峰值显存从 4,763 降至 1,447 MiB，三轮中位吞吐为 382 与 385 输出 token/s。

**English**　Compared vLLM, llama.cpp and Transformers on an RTX 4060 using the same source Qwen checkpoint and prompt token sequences. Profiled prefill and decode with CUDA Events and PyTorch Profiler. A 256 MiB vLLM KV pool reduced sampled peak GPU memory from 4,763 to 1,447 MiB at four clients, with median throughput of 382 and 385 output tokens/s across three repeats.

## AI Agent Backend

**中文**　通过 OpenAI-compatible 流式网关为 Agent 提供共享模型服务，验证跨副本重放和不可确认请求保护。建立 60 题冻结评测，逐项归档结构化输出和工具参数格式失败。

**English**　Developed a shared OpenAI-compatible streaming endpoint with cross-replica replay and explicit handling of ambiguous requests. Built a frozen 60-case quality suite with raw outputs and per-item failure classification for JSON and tool argument formatting.

## 后端开发

**中文**　用 PostgreSQL 条件写入与事务处理并发额度竞争，以 Redis Lua 原子维护限流与租约。构建故障测试覆盖同键并发、重复结算、租约过期、超载背压和服务恢复。

**English**　Implemented atomic quotas and fenced settlement in PostgreSQL alongside Redis Lua rate limits and leases. Built fault tests for same-key races, duplicate settlement, lease expiry, overload backpressure and service recovery.

上述结果来自单机、单物理 GPU 和两个网关进程，数据层使用独立的单实例 Redis 与 PostgreSQL。性能数字对应报告中的模型、负载与运行时配置。[架构与验证边界](v02-serving.md) · [性能报告](v02-performance.md)

## 新增面试题

| 问题 | 要点与源码位置 |
|---|---|
| 两个网关如何共享单卡准入？ | 过期清理、容量检查、添加请求租约由同一 Lua 命令执行。[`LEASE`](../modelserve/distributed.py#L46) |
| Redis 掉线时为什么仍可能获得既有重放？ | PostgreSQL 的已完成重放先于 Redis 限流。如果是新请求则失败关闭。[`start`](../modelserve/distributed.py#L118) |
| 多实例为何不能直接用进程内幂等锁？ | 进程之间不共享内存。PostgreSQL 的事务级咨询锁建立租户加键的串行区间。[`start`](../modelserve/distributed.py#L118) |
| 额度扣减如何避免并发超分？ | 条件 upsert 在相同租户日计数上检查并预留。[`start`](../modelserve/distributed.py#L118) |
| 进程崩溃后如何处理预算？ | 保守保留预算，标记不确定并拒绝 TTL 内自动再执行。[`sweep`](../modelserve/distributed.py#L196) |
| 如何处理两次完成回调？ | 更新必须匹配同一请求 ID、未超期且仍 pending，成功后才修改计数。[`finish`](../modelserve/distributed.py#L170) |
| 两阶段排队的公平性边界？ | 实例本地 FIFO，共享 Redis 使用带截止时间的轮询，实例间无严格 FIFO。[`admit`](../modelserve/gateway.py#L426) |
| 固定到达率与闭环采样为何得到不同延迟？ | 开环继续按时发请求，服务过载时排队持续增长，闭环请求节奏随处理速度下降。[`trial`](../modelserve/compare.py#L143) |
| SLO Goodput 怎样计量？ | 同时满足到达起点的 TTFT 与端到端阈值的完成请求数除以负载窗口。[`summarize`](../modelserve/compare.py#L119) |
| 流文本 chunk 与 token 的 ITL 怎样区分？ | 有 token ID 时只统计相邻单 token 事件，独立记录 text gaps。[`observe`](../modelserve/compare.py#L61) |
| 精确计算 Qwen 0.5B 的 KV bytes/token？ | 2 × 24 层 × 2 KV 头 × 64 维 × 2 字节 = 12,288。[`profile_cuda`](../scripts/profile_cuda.py#L70) |
| 融合 RMSNorm 的正确性与延迟如何检查？ | FP32 归约、FP16 输出逐元素检查、预热后多轮 CUDA event 计时。[`rmsnorm_triton`](../scripts/rmsnorm_triton.py#L13) |
| 为什么 JSON 打分要区分 true 和 1？ | Python 数据结构比较可能把布尔和数字视为相等，规范 JSON 可以检测类型错误。[`score`](../scripts/quality_v02.py#L22) |
| 怎样防止量化评测随结果漂移？ | 评测前固定语料与 rubric，归档数据 SHA、生成参数和所有输出。[`quality_v02`](../scripts/quality_v02.py#L39) |
