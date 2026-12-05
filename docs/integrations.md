# Agent integrations

All smoke tests target a local ModelServe endpoint. Existing project checkouts are used read-only.

| Client | How the integration works |
|---|---|
| AgentForge | Configure the existing adapter's `openai_base_url` to `http://127.0.0.1:8000/v1`, set a local key and set the design/code/test aliases to `qwen-local`. The example invokes its actual adapter in strict mode, which fails if the underlying call fails. [AgentForge](https://github.com/wjy-Jerry/AgentForge) |
| AgentGuard | Register ModelServe as a bounded inference tool. A user-originated call is authorized and a document-originated call is denied before dispatch. The example inspects both outcomes and the real audit events. [AgentGuard](https://github.com/wjy-Jerry/AgentGuard) |
| CookMate | Its checked-in vision client uses Ollama's `/api/chat` and image inputs. The current Qwen route is text-only. This vision route remains outside the exercised configurations. [CookMate](https://github.com/wjy-Jerry/CookMate) |
| LangGraph | Two graph nodes call the shared gateway to answer and summarize a question. Both model calls are local. |

```powershell
python -m pip install -e ".[agent]"
python -m examples.langgraph_demo
python -m examples.integration_smoke agentforge C:/src/AgentForge
python -m examples.integration_smoke agentguard C:/src/AgentGuard
```

The AgentForge example also needs its checkout's Python dependencies, including `python-dotenv`. If tenant authentication is enabled, set `MODELSERVE_API_KEY` for these clients.

The live runs used AgentForge commit `b07b9350319807d3ad0f45df2e7305e4775620f1`, AgentGuard commit `5de7e1376a08f941440c2dc1e76936bc7485fe12`, and LangGraph 1.2.25. [CLI, Agent and monitoring evidence](../evidence/demo/) includes stdout, AgentGuard audit events, an OTLP trace with connected server and client spans, and the Grafana dashboard querying Prometheus.
