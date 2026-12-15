# Kubernetes inference acceptance

This branch starts at the published inference experiment commit
`d0254f9a595a68c8462b250c3372a96f645b9922`. The release gate is fixed before
collecting new measurements.

| Gate | Required evidence |
| --- | --- |
| Correctness | Go tests and real Kubernetes API integration pass. Owned children converge, rollout changes the Pod template, and readiness never includes terminating endpoints. |
| Local Kubernetes | A fresh kind or equivalent local cluster exercises real Pods, replacement, streaming, scaling and a live dependency failure. A bare API server test is a separate result. |
| GPU | At least one real pinned vLLM CUDA worker serves through the scheduler and existing ModelServe Gateway with an accounted streaming response. |
| Isolation and observability | Deterministic comparisons identify simulated workers. Prometheus metrics and trace propagation are verified. Backpressure, timeout and cancellation release slots. |
| Evidence | Four policies replay the same offered workload in repeated trials. Complete timing and failures are retained. A preferred policy must improve the desired SLO without an unacceptable cohort regression. |
| Delivery | Chart rendering, CRD generation and CI pass. Historic tags and experiment evidence remain available. |

The target is a one-host environment. The simulator can test multi-worker logic,
and one WSL2 CUDA worker can validate GPU integration. Independent GPUs,
production HA and native Gateway API extension conformance are outside the lab.
If a gate is unmet, publish the branch and evidence as experimental work.
