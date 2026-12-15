# Kubernetes inference résumé notes

- 中文：基于 Go 与 Kubebuilder 实现 Kubernetes 推理 Operator，使用两个 CRD 管理模型工作负载和服务策略。以 Deployment、EndpointSlice 和 Pod UID 实现滚动更新、健康实例发现及替换隔离。
- English: Built a Go/Kubebuilder Kubernetes operator for declarative LLM deployment and inference policies, with rollout, readiness, EndpointSlice discovery, and Pod UID fencing during endpoint replacement.
- 中文：实现独立的多实例 SSE 路由，比较轮询、最少在途、负载估计和前缀亲和。复用 ModelServe Gateway 的 Redis 限流、租约和 PostgreSQL 幂等，验证有界排队、请求取消及故障恢复。
- English: Implemented a bounded SSE inference router and compared round robin, least outstanding, queued-work estimates, and prefix affinity. Preserved the existing Redis leases and PostgreSQL idempotency path.
- 中文：建立控制面、模拟多实例和真实单卡 CUDA 的验证路径，采集 TTFT、TPOT、SLO Goodput 和 OTel 链路。实验结果与硬件范围见分支报告。
- English: Built API-server, simulated multi-worker, and real single-GPU validation paths with TTFT, TPOT, SLO goodput, and OpenTelemetry. The experiment report scopes each result to its measured environment.
