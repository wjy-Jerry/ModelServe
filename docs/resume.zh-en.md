# ModelServe 双语简历表述

## AI Infra 实习

**中文**　构建基于 FastAPI 的单机推理网关，将多个应用接入本地 CUDA 模型服务。实现有界 FIFO、并发控制、请求级超时和取消、上游熔断与 Prometheus 指标，使用 GitHub Actions 运行 CPU 契约测试。

**English**　Built a FastAPI inference gateway that serves multiple applications from one local CUDA model endpoint. Implemented bounded FIFO admission, concurrency control, request deadlines, cancellation, circuit breaking and Prometheus instrumentation, with CPU contract tests in GitHub Actions.

## 大模型推理实习

**中文**　在 RTX 4060 Laptop GPU 上部署 Qwen2.5-0.5B-Instruct，验证 llama.cpp CUDA 层卸载。构建记录逐请求 TTFT、ITL、TPOT 和显存采样的负载工具，评估并发、前缀缓存、上下文长度与 Q4/Q8 量化，并用 Transformers FP16 串行与固定批次作基线。

**English**　Deployed Qwen2.5-0.5B-Instruct on an RTX 4060 Laptop GPU and verified llama.cpp CUDA layer offload. Built a load generator that records per-request TTFT, ITL, TPOT and GPU memory samples. Evaluated concurrency, prefix caching, context lengths and Q4/Q8 quantization alongside a Transformers FP16 serial and fixed-batch baseline.

## AI Agent 后端实习

**中文**　将同一 OpenAI-compatible 推理网关接入 AgentForge 严格模式和双节点 LangGraph 流程，并通过 AgentGuard 验证调用授权、非可信文档来源拒绝与审计事件。提供 Python SDK 与流式 CLI。

**English**　Integrated a shared OpenAI-compatible inference gateway with AgentForge in strict mode and a two-node LangGraph workflow. Verified authorized execution, document-origin denial and audit events through AgentGuard. Delivered a Python SDK and streaming CLI.

## 生产级后端实习

**中文**　使用 asyncio 与 SQLite WAL 实现按租户限流、输出 token 预算预留和结算、非流式幂等重放。以自动化测试覆盖队列溢出、超时后恢复、熔断探测、流截断和客户端取消。

**English**　Used asyncio and SQLite WAL to implement tenant rate limits, output-token reservation and settlement, and idempotent replay for non-streaming requests. Added automated tests for queue overflow, timeout recovery, circuit breaker probes, truncated streams and client disconnects.

## 项目凭据

- [ModelServe GitHub](https://github.com/wjy-Jerry/ModelServe)
- [候选版本 v0.1.0-rc.1](https://github.com/wjy-Jerry/ModelServe/releases/tag/v0.1.0-rc.1) · [标签对应 Commit](https://github.com/wjy-Jerry/ModelServe/commit/v0.1.0-rc.1)
- [GPU 实测、生成预算和失败案例](experiments.md)
- [50 道源码题及 30 道推理与 GPU 性能题](interviews.zh-CN.md)
