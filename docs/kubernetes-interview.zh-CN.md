# 50 道 Kubernetes 推理基础设施面试题

源码入口按问题分组，性能题可对照实验数据和复现脚本。

## Kubernetes API 与控制器

1. 为什么把 ModelDeployment 与 InferenceService 分成两个 CRD？
2. spec、status 与 observedGeneration 分别由谁写入？如何发现陈旧状态？
3. 为什么读取 Deployment 的 ReadyReplicas 时还要检查 UpdatedReplicas？
4. 多次收到同一个 reconcile 请求时，哪些更新应该成为空操作？
5. 如何识别已存在的同名 Service 或 Deployment 是否属于这个 CR？
6. 清理子资源为什么可以使用 owner reference？何时需要 finalizer？
7. 调整 worker image 或 args 时，Kubernetes 如何识别新 ReplicaSet？
8. 为什么单张 GPU 常选择 maxSurge=0？它如何影响更新时的可用性？
9. Startup、Readiness、Liveness probe 分别控制什么？
10. 为什么 EndpointSlice 的 service-name、Ready、Terminating 和 Pod UID 都重要？
11. 当 CR 被删除时，Router 如何撤下 alias？正在执行的请求如何处理？
12. Operator 重启后，哪些状态由 Kubernetes 恢复，哪些统计重新建立？
13. Controller 的 RBAC 如何做到命名空间范围？为什么 Router 仍只跑一副本？
14. Kubernetes envtest 运行哪些组件？它能验证哪些行为？哪些要用 kind？
15. 如何避免动态模型注册与现有网关静态 alias 定义产生版本错配？

[API 类型](../kube/api/v1alpha1/types.go) · [控制器](../kube/internal/controller/controllers.go)

## 请求路由与推理调度

16. Pod 调度、Gateway 路由和 vLLM iteration scheduler 有何职责区别？
17. Round Robin 在长短请求混合时可能出现什么偏差？
18. Least Outstanding 在所有在途请求成本差别大时有什么限制？
19. QueueAware 估算的是哪些工作量？如何接入可信的 Worker 队列指标？
20. 为什么客户端声明的 Token 数不能直接信任？字节数估计有什么局限？
21. PrefixAware 将什么条件视为“最近可能有缓存”？
22. 为什么 Prefix affinity hit 与 Engine KV cache hit 要分别统计？
23. 怎样让 Cache-aware 策略在热点 Worker 已满时回退？
24. Pod 替换或软件升级以后，怎样使旧缓存定位失效？
25. 如何避免在每个 Worker 上积累无界的前缀状态？
26. 当已有等待请求时，新到请求是否可能先抢到槽位？如何验证公平性？
27. 满队列、入队超时、Worker 超时各返回什么？为什么要区分指标？
28. 流式已发送首段正文时，为什么透明重试可能破坏协议或核算？
29. 如何验证取消传递至 Worker 而且租约只释放一次？
30. 在 Go HTTP Handler 中如何区分入口取消、上游 HTTP 错误和流内错误？
31. SSE 的空行、DONE 事件和 usage chunk 对下游有哪些影响？
32. 为什么真实 vLLM 和模拟 Worker 的吞吐及缓存命中率要分开解释？
33. 同源权重下，哪些方面仍可能让两套 inference runtime 的输出不同？
34. 怎样构造请求固定到达率和突发负载？如何记录客户端滞后？
35. 短请求 P95 改善时，为什么还要看长请求尾部和成功分母？

[路由器](../kube/internal/routing/http.go) · [Admission Pool](../kube/internal/routing/pool.go)

## 伸缩、观测与验证

36. 扩容基于队列深度与 TTFT 时，哪些反馈可先于平均吞吐发出压力信号？
37. 采样只包含已完成请求有什么偏差？
38. 为什么扩容后应等待新 Worker Ready 再决定下一步？
39. 如何通过冷却和安静窗口减少缩容抖动？
40. 多个 InferenceService 引用同一个 ModelDeployment 时，如何保证唯一伸缩所有权？
41. Redis 或 PostgreSQL 故障时，网关为什么仍可能报告 liveness 为 200？
42. 非流式响应的幂等持久化怎样验证在 PostgreSQL 重启后仍可回放？
43. 强杀 Worker 后如何区分容量恢复时间与应用请求的失败数量？
44. 网络延迟注入与在应用内 sleep 分别能验证什么？
45. TTFT 的计时起点、首段可见文本与真实首 Token 如何区分？
46. 如何只在事件覆盖完整输出 Token 时报告 TPOT？
47. Prometheus Histogram 的 P95 如何从多个 Pod 汇总？
48. 使用 W3C Trace Context 时，怎样验证 Gateway、Router 和 Worker 属于同一条链路？
49. 为什么本机 kind 的多个节点不能证明多 GPU 生产集群能力？
50. 什么发布门槛能同时防止高吞吐掩盖 SLO 退化和普通测试掩盖 Kubernetes 故障？

[伸缩决策](../kube/internal/controller/scale.go) · [Chart 与监控](../kube/helm/modelserve) · [验收标准](kubernetes-acceptance.md)
