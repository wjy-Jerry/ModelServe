import asyncio
import json

import httpx

from modelserve.config import Settings
from modelserve.gateway import create_app

CHAT = {"model": "local", "messages": [{"role": "user", "content": "Hello"}], "max_tokens": 5}


def completion():
    return {"id": "chat-1", "model": "backend", "choices": [{"message": {"content": "Hi"}}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}}


def setup(tmp_path, handler, keys=None, endpoints=None, **overrides):
    settings = Settings.model_validate({
        "db": tmp_path / "ledger.sqlite", "queue_timeout": 0.1, "request_timeout": 0.2,
        "models": {"local": {"revision": "fixed", "concurrency": 1, "queue": 1,
                             "endpoints": endpoints or [{"base_url": "http://backend", "model": "engine"}]}},
        **overrides,
    })
    upstream = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    app = create_app(settings, upstream, keys=keys or {})
    return upstream, httpx.AsyncClient(base_url="http://gateway", transport=httpx.ASGITransport(app=app))


def test_auth_usage_quota_and_replay(tmp_path):
    calls = 0

    async def backend(request):
        nonlocal calls
        calls += 1
        assert json.loads(request.content)["model"] == "engine"
        return httpx.Response(200, json=completion())

    async def exercise():
        upstream, gateway = setup(tmp_path, backend, keys={"r1": "secret"}, daily_output_limit=6)
        async with upstream, gateway:
            assert (await gateway.get("/v1/models")).status_code == 401
            headers = {"Authorization": "Bearer secret", "Idempotency-Key": "once"}
            original = await gateway.post("/v1/chat/completions", json=CHAT, headers=headers)
            assert original.status_code == 200
            assert original.json()["model"] == "local"
            replay = await gateway.post("/v1/chat/completions", json=CHAT, headers=headers)
            assert replay.headers["x-idempotency-replayed"] == "true"
            assert replay.json() == original.json()
            conflict = await gateway.post("/v1/chat/completions", json={**CHAT, "temperature": 0},
                                          headers=headers)
            assert conflict.status_code == 409
            quota = await gateway.post("/v1/chat/completions", json=CHAT,
                                       headers={"Authorization": "Bearer secret"})
            assert quota.status_code == 429
            metrics = await gateway.get("/metrics")
            assert 'modelserve_tokens_total{direction="output",model="local"} 2.0' in metrics.text
        assert calls == 1

    asyncio.run(exercise())


def test_stream_usage_and_terminal_event(tmp_path):
    async def backend(request):
        assert json.loads(request.content)["stream_options"] == {"include_usage": True}
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, text=(
            'data: {"model":"engine","choices":[{"delta":{"content":"Hi"}}]}\n\n'
            'data: {"model":"engine","choices":[],"usage":{"completion_tokens":1}}\n\n'
            'data: [DONE]\n\n'
        ))

    async def exercise():
        upstream, gateway = setup(tmp_path, backend)
        async with upstream, gateway:
            response = await gateway.post("/v1/chat/completions", json={**CHAT, "stream": True})
            assert response.status_code == 200
            assert response.headers["content-type"].startswith("text/event-stream")
            assert '"model": "local"' in response.text
            assert response.text.endswith("data: [DONE]\n\n")
            assert "x-modelserve-queue-ms" in response.headers
            bad = await gateway.post("/v1/chat/completions", json={**CHAT, "n": 2})
            assert bad.status_code == 422

    asyncio.run(exercise())


def test_queue_rejection_and_recovery_after_timeout(tmp_path):
    async def exercise():
        entered = asyncio.Event()
        recover = False

        async def backend(_request):
            if recover:
                return httpx.Response(200, json=completion())
            entered.set()
            await asyncio.sleep(5)

        upstream, gateway = setup(tmp_path, backend)
        async with upstream, gateway:
            running = asyncio.create_task(gateway.post("/v1/chat/completions", json=CHAT))
            await entered.wait()
            waiting = asyncio.create_task(gateway.post("/v1/chat/completions", json=CHAT))
            await asyncio.sleep(0.02)
            overflow = await gateway.post("/v1/chat/completions", json=CHAT)
            assert overflow.status_code == 503
            assert (await waiting).status_code == 504
            assert (await running).status_code == 504
            recover = True
            assert (await gateway.post("/v1/chat/completions", json=CHAT)).status_code == 200

    asyncio.run(exercise())


def test_failover_breaker_and_half_open(tmp_path):
    async def exercise():
        calls = []
        primary_healthy = False

        async def backend(request):
            calls.append(request.url.host)
            if request.url.host == "primary" and not primary_healthy:
                return httpx.Response(503)
            return httpx.Response(200, json=completion())

        upstream, gateway = setup(
            tmp_path, backend, breaker_threshold=1, breaker_reset=0.05,
            endpoints=[{"base_url": "http://primary", "model": "engine"},
                       {"base_url": "http://secondary", "model": "engine"}],
        )
        async with upstream, gateway:
            assert (await gateway.post("/v1/chat/completions", json=CHAT)).status_code == 200
            assert (await gateway.post("/v1/chat/completions", json=CHAT)).status_code == 200
            primary_healthy = True
            await asyncio.sleep(0.06)
            assert (await gateway.post("/v1/chat/completions", json=CHAT)).status_code == 200
            assert calls == ["primary", "secondary", "secondary", "primary"]

    asyncio.run(exercise())


def test_client_disconnect_closes_upstream_and_releases_slot(tmp_path):
    class OpenStream(httpx.AsyncByteStream):
        def __init__(self):
            self.closed = False

        async def __aiter__(self):
            yield b'data: {"choices":[{"delta":{"content":"Hi"}}]}\n\n'
            await asyncio.sleep(5)

        async def aclose(self):
            self.closed = True

    async def exercise():
        body = OpenStream()

        async def backend(request):
            if not json.loads(request.content)["stream"]:
                return httpx.Response(200, json=completion())
            return httpx.Response(200, stream=body, headers={"content-type": "text/event-stream"})

        settings = Settings.model_validate({
            "db": tmp_path / "ledger.sqlite",
            "models": {"local": {"revision": "fixed", "concurrency": 1, "queue": 0,
                                 "endpoints": [{"base_url": "http://backend", "model": "engine"}]}},
        })
        async with httpx.AsyncClient(transport=httpx.MockTransport(backend)) as upstream:
            app = create_app(settings, upstream, keys={})
            disconnect = asyncio.Event()
            first = True

            async def receive():
                nonlocal first
                if first:
                    first = False
                    return {"type": "http.request", "body": json.dumps({**CHAT, "stream": True}).encode()}
                await disconnect.wait()
                return {"type": "http.disconnect"}

            async def send(message):
                if message["type"] == "http.response.start":
                    assert message["status"] == 200
                if message["type"] == "http.response.body" and message.get("body"):
                    disconnect.set()

            scope = {"type": "http", "asgi": {"spec_version": "2.3"}, "http_version": "1.1",
                     "method": "POST", "path": "/v1/chat/completions",
                     "headers": [(b"content-type", b"application/json")],
                     "query_string": b"", "scheme": "http"}
            await asyncio.wait_for(app(scope, receive, send), timeout=1)
            assert body.closed
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                         base_url="http://gateway") as gateway:
                assert (await gateway.post("/v1/chat/completions", json=CHAT)).status_code == 200

    asyncio.run(exercise())


def test_truncated_stream_returns_terminal_error(tmp_path):
    async def backend(_request):
        return httpx.Response(200, headers={"content-type": "text/event-stream"},
                              text='data: {"choices":[]}\n\n')

    async def exercise():
        upstream, gateway = setup(tmp_path, backend)
        async with upstream, gateway:
            result = await gateway.post("/v1/chat/completions", json={**CHAT, "stream": True})
            assert '"code": "502"' in result.text
            assert result.text.endswith("data: [DONE]\n\n")

    asyncio.run(exercise())


def test_upstream_oom_is_reported_without_internal_details(tmp_path):
    async def backend(request):
        if json.loads(request.content)["messages"][0]["content"] == "oom":
            return httpx.Response(500, json={"error": "CUDA out of memory in internal worker"})
        return httpx.Response(200, json=completion())

    async def exercise():
        upstream, gateway = setup(tmp_path, backend)
        async with upstream, gateway:
            for stream in (False, True):
                result = await gateway.post("/v1/chat/completions", json={
                    **CHAT, "stream": stream, "messages": [{"role": "user", "content": "oom"}],
                })
                assert result.status_code == 503
                assert result.json()["error"]["message"] == "Inference backend is out of device memory"
                assert "internal worker" not in result.text
            assert (await gateway.post("/v1/chat/completions", json=CHAT)).status_code == 200

    asyncio.run(exercise())
