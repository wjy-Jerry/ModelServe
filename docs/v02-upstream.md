# Upstream contribution exploration

Three issues or code paths were investigated against the actual test hardware.

- **llama.cpp Windows checkout.** A shallow checkout of b13004 under a deep Windows path failed on three Svelte filenames. The inference and conversion code paths were unaffected. Git for Windows long-path handling or a shorter checkout path is the appropriate local mitigation. This is a Git checkout constraint, with no demonstrated inference code defect. [llama.cpp source](https://github.com/ggml-org/llama.cpp/tree/b13004) · [Contributing](https://github.com/ggml-org/llama.cpp/blob/master/CONTRIBUTING.md) · [AI-assisted contribution rules](https://github.com/ggml-org/llama.cpp/blob/master/AGENTS.md)
- **vLLM pinned memory.** The open report concerns an AMD ROCm platform discrepancy. CUDA pinned memory has a separate platform check. An RTX reproduction cannot validate the ROCm bug or its patch. [Issue #49861](https://github.com/vllm-project/vllm/issues/49861) · [CUDA platform source](https://github.com/vllm-project/vllm/blob/main/vllm/platforms/cuda.py)
- **SGLang multimodal IPC.** The open report concerns CUDA IPC in multimodal transport on WSL2. The measured text-only workload cannot independently establish that failure. The reported CPU-transport workaround can be checked with a compatible multimodal checkpoint in a separate experiment. [Issue #35385](https://github.com/sgl-project/sglang/issues/35385)

No upstream PR was submitted. The locally reproduced checkout and dependency-download failures are included as reproducibility findings. Any submission requires the user's review of an independently validated change and the upstream AI disclosure.
