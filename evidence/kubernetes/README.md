# Kubernetes lab evidence

| Evidence | Contents |
| --- | --- |
| [baseline](baseline/) and [compressed](compressed/) | 12 individual run files per pace. Each gzip file contains a complete 144-request JSON run and the SHA-256 of the offered workload. `rollouts.log` and `router.prom` capture fixture restarts and router metrics. |
| [cuda-streaming.json](cuda-streaming.json), [environment.txt](environment.txt), [gpu-samples.csv](gpu-samples.csv), [vllm-startup.log](vllm-startup.log) | Actual vLLM messages, frame timestamps, model usage, installed versions, weight hash, and device samples. |
| [kind-e2e.json](kind-e2e.json), [kind-e2e-nodeport.json](kind-e2e-nodeport.json), [store-faults.json](store-faults.json), [tcp-delay.csv](tcp-delay.csv) | Pod lifecycle and scaling via port-forward and NodePort, real datastore stop/restart, and paired network-delay observations. |
| [trace-span-export.log](trace-span-export.log), [prometheus-up.json](prometheus-up.json), [prometheus-router.json](prometheus-router.json), [prometheus-vllm.json](prometheus-vllm.json), [grafana-datasource.json](grafana-datasource.json) | Exported spans for one trace, actual scrape targets, scheduler and vLLM counters, and a query through Grafana. |
| [trace-cuda-export.log](trace-cuda-export.log), [trace-cuda-vllm-startup.log](trace-cuda-vllm-startup.log), [traced-cuda.sse.gz](traced-cuda.sse.gz) | Actual Gateway → Router → vLLM trace, traced CUDA engine configuration and the matching eight-token SSE stream. |
| [netem.log](netem.log), [gpu-bridge-debug.log](gpu-bridge-debug.log), [envtest-cel-first.log](envtest-cel-first.log), [e2e-rollout-first.log](e2e-rollout-first.log) | Kernel shaping unavailable, erroneous dual-stack bridge address, rejected CRD rule, and original rollout test failure. |

```bash
gzip -dc evidence/kubernetes/compressed/RoundRobin-1.json.gz | jq '.summary'
```

See the [experiment report](../../docs/kubernetes-experiments.md) for the
conditions, metric definitions, limitations and reproduction guide.
