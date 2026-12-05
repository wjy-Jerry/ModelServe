"""OpenAI-compatible inference gateway."""
import asyncio
import hashlib
import json
import logging
import os
import secrets
import socket
import time
import uuid
from contextlib import asynccontextmanager, nullcontext
from typing import Any

import anyio
import httpx
from fastapi import FastAPI, Header, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel, ConfigDict, Field

from .admission import Admission, Circuit
from .config import Settings
from .distributed import distributed_from_env
from .state import Ledger, Rejected

log = logging.getLogger("modelserve")
TRANSIENT = {502, 503, 504}


class Chat(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str
    messages: list[dict] = Field(min_length=1)
    stream: bool = False
    n: int = Field(default=1, ge=1, le=1)
    max_tokens: int | None = Field(default=None, gt=0)
    max_completion_tokens: int | None = Field(default=None, gt=0)
    stream_options: dict[str, Any] | None = None


class ManagedStream(StreamingResponse):
    def __init__(self, iterator, cleanup, **kwargs):
        super().__init__(iterator, **kwargs)
        self.cleanup = cleanup

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            with anyio.CancelScope(shield=True):
                try:
                    await self.body_iterator.aclose()
                finally:
                    await self.cleanup()


def error(status, message):
    return {"error": {"message": message, "type": "modelserve_error", "code": str(status)}}


def sse(payload):
    return "data: " + json.dumps(payload, ensure_ascii=False) + "\n\n"


async def until_disconnect(request, coroutine):
    async def disconnected():
        while True:
            if (await request.receive())["type"] == "http.disconnect":
                return

    operation = asyncio.create_task(coroutine)
    disconnect = asyncio.create_task(disconnected())
    try:
        await asyncio.wait((operation, disconnect), return_when=asyncio.FIRST_COMPLETED)
        if operation.done():
            return await operation
        raise Rejected(499, "Client disconnected")
    finally:
        for task in (operation, disconnect):
            if not task.done():
                task.cancel()
        await asyncio.gather(operation, disconnect, return_exceptions=True)


class Metrics:
    def __init__(self):
        self.registry = CollectorRegistry()
        options = {"registry": self.registry}
        self.requests = Counter("modelserve_requests", "Completed requests",
                                ["model", "outcome"], **options)
        self.queue = Histogram("modelserve_queue_seconds", "Gateway queue duration",
                               ["model"], **options)
        self.latency = Histogram("modelserve_request_seconds", "Admitted request duration",
                                 ["model"], **options)
        self.first = Histogram("modelserve_first_content_seconds", "Gateway TTFT proxy",
                               ["model"], **options)
        self.tokens = Counter("modelserve_tokens", "Tokens reported by the upstream",
                              ["model", "direction"], **options)
        self.active = Gauge("modelserve_active", "Current admissions", ["model"], **options)
        self.waiting = Gauge("modelserve_waiting", "Current queue depth", ["model"], **options)


def configure_tracing(app, client):
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
    from opentelemetry.instrumentation.httpx import HTTPXClientInstrumentor
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor

    provider = TracerProvider(resource=Resource.create({"service.name": "modelserve"}))
    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
    FastAPIInstrumentor.instrument_app(app, tracer_provider=provider)
    HTTPXClientInstrumentor.instrument_client(client, tracer_provider=provider)
    return provider


def create_app(settings, client=None, keys=None, distributed=None):
    metrics = Metrics()
    admissions = {
        name: Admission(model.concurrency, model.queue) for name, model in settings.models.items()
    }
    circuits = {
        str(endpoint.base_url): Circuit(settings.breaker_threshold, settings.breaker_reset)
        for model in settings.models.values() for endpoint in model.endpoints
    }
    for name, gate in admissions.items():
        metrics.active.labels(name).set_function(lambda gate=gate: gate.active)
        metrics.waiting.labels(name).set_function(lambda gate=gate: len(gate.waiters))
    ledger = None if distributed else Ledger(settings.db, settings)
    instance = os.getenv("MODELSERVE_INSTANCE", socket.gethostname())
    api_keys = keys if keys is not None else json.loads(os.getenv("MODELSERVE_KEYS_JSON", "{}"))
    if not isinstance(api_keys, dict) or any(
        not isinstance(user, str) or not user or not isinstance(key, str) or not key.isascii()
        or not key or any(c.isspace() for c in key) for user, key in api_keys.items()
    ) or len(set(api_keys.values())) != len(api_keys):
        raise ValueError("MODELSERVE_KEYS_JSON must map users to distinct nonempty ASCII keys")
    upstream = client or httpx.AsyncClient(
        timeout=httpx.Timeout(None, connect=settings.connect_timeout), trust_env=False,
        headers=({"Authorization": "Bearer " + os.environ["MODELSERVE_UPSTREAM_KEY"]}
                 if os.getenv("MODELSERVE_UPSTREAM_KEY") else {}),
    )

    @asynccontextmanager
    async def lifespan(_app):
        async def maintain():
            while True:
                try:
                    await distributed.sweep()
                except distributed.errors:
                    log.warning("Distributed lease reconciliation deferred")
                await asyncio.sleep(10)

        maintenance = None
        try:
            if distributed:
                await distributed.open()
                maintenance = asyncio.create_task(maintain())
            yield
        finally:
            if maintenance:
                maintenance.cancel()
                await asyncio.gather(maintenance, return_exceptions=True)
                await distributed.close()
            if client is None:
                await upstream.aclose()
            if provider:
                provider.shutdown()

    app = FastAPI(title="ModelServe", lifespan=lifespan)
    provider = configure_tracing(app, upstream) if os.getenv("MODELSERVE_OTLP") == "1" else None
    tracer = provider.get_tracer("modelserve.state") if provider else None

    def state_span(name, alias):
        return (tracer.start_as_current_span(name, attributes={"modelserve.model": alias})
                if tracer else nullcontext())

    def identify(authorization):
        if not api_keys:
            return "local"
        if authorization and authorization.startswith("Bearer "):
            token = authorization[7:]
            if token.isascii():
                for user, expected in api_keys.items():
                    if secrets.compare_digest(token, expected):
                        return user
        raise Rejected(401, "Missing or invalid API key")

    @app.exception_handler(Rejected)
    async def handle_rejection(_request, exc):
        return JSONResponse(error(exc.status, str(exc)), status_code=exc.status)

    @app.get("/healthz")
    async def live():
        return {"status": "ok"}

    @app.get("/readyz")
    async def ready():
        async def probe(endpoint):
            try:
                async with asyncio.timeout(settings.health_timeout):
                    response = await upstream.get(str(endpoint.base_url).rstrip("/") + endpoint.health_path)
                    return response.is_success
            except (httpx.HTTPError, TimeoutError):
                return False

        async def check(name, model):
            results = await asyncio.gather(*(probe(endpoint) for endpoint in model.endpoints))
            return name, any(results)

        states = dict(await asyncio.gather(*(check(*entry) for entry in settings.models.items())))
        payload = {"models": states}
        ok = all(states.values())
        if distributed:
            payload["distributed_state"] = await distributed.health()
            ok = ok and payload["distributed_state"]
        return JSONResponse(payload, status_code=200 if ok else 503)

    @app.get("/metrics")
    async def scrape():
        return Response(generate_latest(metrics.registry),
                        media_type="text/plain; version=0.0.4")

    @app.get("/v1/models")
    async def models(authorization: str | None = Header(default=None)):
        identify(authorization)
        return {"object": "list", "data": [
            {"id": name, "object": "model", "created": 0, "owned_by": "modelserve",
             "revision": model.revision} for name, model in settings.models.items()
        ]}

    async def open_upstream(model, payload):
        for endpoint in model.endpoints:
            base = str(endpoint.base_url).rstrip("/")
            circuit = circuits[str(endpoint.base_url)]
            ticket = circuit.claim()
            if ticket is None:
                continue
            try:
                response = await upstream.send(upstream.build_request(
                    "POST", base + "/v1/chat/completions", json={**payload, "model": endpoint.model}
                ), stream=True)
            except httpx.HTTPError:
                circuit.complete(ticket, False)
                continue
            except BaseException:
                circuit.complete(ticket, None)
                raise
            if response.status_code in TRANSIENT:
                circuit.complete(ticket, False)
                await response.aclose()
                continue
            return response, circuit, ticket
        raise Rejected(503, "No inference endpoint is available")

    @app.post("/v1/chat/completions")
    async def chat(body: Chat, request: Request, authorization: str | None = Header(default=None),
                   idempotency_key: str | None = Header(default=None, max_length=128)):
        user = identify(authorization)
        if body.model not in settings.models:
            raise Rejected(404, "Model alias is not registered")
        if body.stream and idempotency_key:
            raise Rejected(400, "Idempotency-Key requires a non-streaming request")
        if body.max_tokens and body.max_completion_tokens and body.max_tokens != body.max_completion_tokens:
            raise Rejected(400, "Conflicting output budgets")
        model = settings.models[body.model]
        budget = body.max_tokens or body.max_completion_tokens or model.max_output
        if budget > model.max_output:
            raise Rejected(400, "Output budget exceeds the model limit")
        # Disallow upstream-only controls that can override the gateway output budget.
        if {"n_predict", "max_new_tokens", "min_new_tokens", "min_tokens"} & body.model_extra.keys():
            raise Rejected(400, "Use max_tokens to set the output budget")
        payload = body.model_dump(exclude_none=True, exclude={"max_completion_tokens"})
        payload["max_tokens"] = budget
        if body.stream:
            payload["stream_options"] = {**(payload.get("stream_options") or {}), "include_usage": True}
        digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
        request_id = uuid.uuid4().hex
        headers = {"x-request-id": request_id}
        if distributed:
            headers["x-modelserve-instance"] = instance
            try:
                with state_span("shared_state.reserve", body.model):
                    day, replay = await distributed.start(user, idempotency_key, digest, budget,
                                                          body.model, request_id)
            except distributed.errors as exc:
                raise Rejected(503, "Shared request state is unavailable") from exc
        else:
            day, replay = ledger.start(user, idempotency_key, digest, budget)
        if replay is not None:
            return JSONResponse(replay, headers={**headers, "x-idempotency-replayed": "true"})

        started = time.perf_counter()
        gate = admissions[body.model]
        admitted = False
        response = None
        circuit = None
        ticket = None
        circuit_outcome = None
        result = None
        outcome = "cancelled"
        billed = 0
        input_tokens = None
        queue_time = 0.0
        shared_attempt = False
        accounted = False

        def account(usage):
            nonlocal accounted, billed, input_tokens
            if accounted or not isinstance(usage, dict):
                return
            accounted = True
            for direction, field in (("input", "prompt_tokens"), ("output", "completion_tokens")):
                value = usage.get(field)
                if type(value) is int and value >= 0:
                    metrics.tokens.labels(body.model, direction).inc(value)
            if type(usage.get("completion_tokens")) is int and usage["completion_tokens"] >= 0:
                billed = usage["completion_tokens"]
            if type(usage.get("prompt_tokens")) is int and usage["prompt_tokens"] >= 0:
                input_tokens = usage["prompt_tokens"]

        async def cleanup():
            if circuit:
                circuit.complete(ticket, circuit_outcome)
            if admitted:
                gate.release()
            if response is not None:
                try:
                    await response.aclose()
                except httpx.HTTPError:
                    log.warning("Closing upstream transport failed for request %s", request_id)
            if distributed:
                if shared_attempt:
                    try:
                        await distributed.exit(body.model, request_id)
                    except distributed.errors:
                        log.warning("Shared admission token %s will expire", request_id)
                try:
                    with state_span("postgres.settle", body.model):
                        await distributed.finish(user, day, idempotency_key, budget, billed, result,
                                                 request_id, outcome, input_tokens)
                except distributed.errors:
                    log.warning("Settlement deferred for request %s", request_id)
            else:
                ledger.finish(user, day, idempotency_key, budget, billed, result)
            metrics.requests.labels(body.model, outcome).inc()
            if admitted:
                metrics.latency.labels(body.model).observe(time.perf_counter() - started - queue_time)
            log.info(json.dumps({"request_id": request_id, "model": body.model, "outcome": outcome,
                                 "queue_ms": round(queue_time * 1000, 3), "billed_output": billed}))

        async def prepare_stream():
            nonlocal response, circuit, ticket
            response, circuit, ticket = await open_upstream(model, payload)

        async def feed(deadline):
            nonlocal outcome, circuit_outcome
            first = True
            done = False
            saw_error = False
            try:
                async with asyncio.timeout_at(deadline):
                    data = []
                    async for line in response.aiter_lines():
                        if line.startswith("data:"):
                            data.append(line[5:].lstrip(" "))
                        elif not line and data:
                            event = "\n".join(data)
                            data.clear()
                            if event == "[DONE]":
                                done = True
                                break
                            chunk = json.loads(event)
                            if "error" in chunk:
                                saw_error = True
                            if chunk.get("usage"):
                                account(chunk["usage"])
                            if "model" in chunk:
                                chunk["model"] = body.model
                            if first and any(
                                choice.get("delta", {}).get("content") or choice.get("delta", {}).get("tool_calls")
                                for choice in chunk.get("choices", [])
                            ):
                                metrics.first.labels(body.model).observe(time.perf_counter() - started)
                                first = False
                            yield sse(chunk)
                    if not done:
                        raise ValueError("upstream SSE ended before its terminal event")
                    outcome = "upstream_error" if saw_error else "ok"
                    circuit_outcome = not saw_error
            except TimeoutError:
                outcome, circuit_outcome = "timeout", False
                yield sse(error(504, "Inference deadline exceeded"))
            except (ValueError, TypeError, AttributeError, httpx.HTTPError):
                outcome, circuit_outcome = "upstream_error", False
                yield sse(error(502, "Invalid or interrupted upstream stream"))
            yield "data: [DONE]\n\n"

        async def one_shot():
            nonlocal result
            await prepare_stream()
            if not response.is_success:
                await reject_upstream()
            data = json.loads(await response.aread())
            if not isinstance(data, dict) or not isinstance(data.get("choices"), list):
                raise ValueError("invalid upstream completion")
            data["model"] = body.model
            result = data
            account(data.get("usage"))

        async def reject_upstream():
            if response.status_code in (500, 507):
                excerpt = bytearray()
                async for block in response.aiter_bytes():
                    excerpt.extend(block[:8192 - len(excerpt)])
                    if len(excerpt) >= 8192:
                        break
                message = excerpt.decode(errors="replace").lower()
                if "out of memory" in message or "cuda oom" in message:
                    raise Rejected(503, "Inference backend is out of device memory")
            raise Rejected(response.status_code, "Upstream rejected inference")

        streaming = False
        try:
            async def admit():
                nonlocal admitted, shared_attempt
                await gate.acquire(settings.queue_timeout)
                admitted = True
                if distributed:
                    shared_attempt = True
                    left = settings.queue_timeout - (time.perf_counter() - started)
                    try:
                        with state_span("redis.admission", body.model):
                            await distributed.enter(body.model, request_id, left)
                    except distributed.errors as exc:
                        raise Rejected(503, "Shared admission is unavailable") from exc

            await until_disconnect(request, admit())
            queue_time = time.perf_counter() - started
            metrics.queue.labels(body.model).observe(queue_time)
            headers["x-modelserve-queue-ms"] = f"{queue_time * 1000:.3f}"
            deadline = asyncio.get_running_loop().time() + settings.request_timeout
            async with asyncio.timeout_at(deadline):
                billed = budget  # Charge the reservation if upstream usage is unavailable.
                if not body.stream:
                    await until_disconnect(request, one_shot())
                    outcome, circuit_outcome = "ok", True
                    return JSONResponse(result, headers=headers)
                await until_disconnect(request, prepare_stream())
                if not response.is_success:
                    await until_disconnect(request, reject_upstream())
                if "text/event-stream" not in response.headers.get("content-type", ""):
                    raise ValueError("invalid content type for upstream SSE")
                streaming = True
                return ManagedStream(feed(deadline), cleanup, media_type="text/event-stream",
                                     headers={**headers, "cache-control": "no-cache",
                                              "x-accel-buffering": "no"})
        except TimeoutError as exc:
            outcome, circuit_outcome = "timeout", False
            raise Rejected(504, "Inference deadline exceeded") from exc
        except Rejected as exc:
            outcome = str(exc.status)
            if exc.status >= 500:
                circuit_outcome = False
            if exc.status != 499:
                billed = 0
            raise
        except (httpx.HTTPError, ValueError, TypeError, AttributeError) as exc:
            outcome, circuit_outcome = "upstream_error", False
            raise Rejected(502, "Invalid upstream response") from exc
        finally:
            if not streaming:
                await cleanup()

    return app


def from_env():
    return configured_app(os.getenv("MODELSERVE_CONFIG", "config/local.json"))


def configured_app(config):
    settings = Settings.load(config)
    return create_app(settings, distributed=distributed_from_env(settings, os.getenv))
