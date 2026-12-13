"""Exercise real gateways and state stores with an explicitly controlled SSE fixture."""
import argparse
import asyncio
import json
import os
from pathlib import Path
import sys
import time
import uuid

import asyncpg
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse
import httpx
from redis import asyncio as redis
import uvicorn


async def wait_for(check, deadline=15):
    end = time.monotonic() + deadline
    while time.monotonic() < end:
        result = await check()
        if result:
            return result
        await asyncio.sleep(.1)
    raise RuntimeError("Timed out waiting for a state transition")


def fixture():
    app = FastAPI()
    signals = {"started": 0, "stream_closed": 0}

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        body = await request.json()
        signals["started"] += 1
        if body["stream"]:
            async def feed():
                try:
                    yield 'data: {"choices":[{"delta":{"content":"fixture"}}]}\n\n'
                    await asyncio.sleep(10)
                finally:
                    signals["stream_closed"] += 1
            return StreamingResponse(feed(), media_type="text/event-stream")
        if body["messages"][0]["content"] == "crash":
            await asyncio.sleep(20)
        return {"choices": [{"message": {"content": "fixture", "role": "assistant"}}],
                "usage": {"prompt_tokens": 4, "completion_tokens": 1}}

    return app, signals


async def control(path, action):
    process = await asyncio.create_subprocess_exec(path, action)
    if await process.wait():
        raise RuntimeError(f"State-store control failed for {action}")


async def main_run(args):
    alias = "perf-" + uuid.uuid4().hex[:12]
    args.out.mkdir(parents=True, exist_ok=True)
    config = args.out / "fault-config.json"
    config.write_text(json.dumps({"queue_timeout": .35, "request_timeout": 2,
                                 "idempotency_ttl": 60, "requests_per_minute": 1000,
                                 "models": {alias: {"revision": "fixture", "concurrency": 1, "queue": 1,
                                                     "max_output": 8, "endpoints": [
                                                         {"base_url": f"http://127.0.0.1:{args.base_port}",
                                                          "model": "fixture"}]}}}), encoding="utf-8")
    env = {**os.environ, "MODELSERVE_POSTGRES_URL": args.postgres, "MODELSERVE_REDIS_URL": args.redis,
           "MODELSERVE_NAMESPACE": alias, "MODELSERVE_KEYS_JSON": json.dumps({alias: "local-fault-fixture"}),
           "MODELSERVE_OTLP": "0"}
    ports = [args.base_port + 1, args.base_port + 2]
    root = [f"http://127.0.0.1:{port}" for port in ports]
    processes = []
    records = []
    app, signals = fixture()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=args.base_port, log_level="warning"))
    serving = asyncio.create_task(server.serve())
    redis_client = redis.from_url(args.redis)

    def record(name, **evidence):
        records.append({"case": name, **evidence})
        (args.out / "fault-results.json").write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")

    async def spawn(index):
        log = args.out / f"gateway-{index}.log"
        with log.open("ab") as stream:
            p = await asyncio.create_subprocess_exec(
                sys.executable, "-m", "modelserve.cli", "serve", "--config", str(config),
                "--port", str(ports[index]), env={**env, "MODELSERVE_INSTANCE": f"fault-{index}"},
                stdout=stream, stderr=stream,
            )
        processes.append(p)
        return p

    async def sql(query, *params):
        conn = await asyncpg.connect(args.postgres, timeout=3)
        try:
            return await conn.fetchval(query, *params)
        finally:
            await conn.close()

    async def pending():
        return await sql("SELECT count(*) FROM ms_requests WHERE model=$1 AND status='pending'", alias)

    async def leases():
        return await redis_client.zcard(f"{alias}:slots:{alias}")

    async def drained():
        return await leases() == 0 and await pending() == 0

    header = {"Authorization": "Bearer local-fault-fixture"}
    async with httpx.AsyncClient(headers=header, trust_env=False, timeout=6.0) as client:
        async def status(index, path):
            try:
                return (await client.get(root[index] + path)).status_code
            except httpx.TransportError:
                return 0

        async def ready(index):
            return await status(index, "/readyz") == 200

        def payload(*, stream=False, content="fast"):
            return {"model": alias, "messages": [{"role": "user", "content": content}],
                    "max_tokens": 8, "stream": stream}

        routes = [address + "/v1/chat/completions" for address in root]

        async def healthy_reply(index):
            return (await client.post(routes[index], json=payload())).status_code == 200

        try:
            a = await spawn(0)
            await spawn(1)
            for index in range(2):
                await wait_for(lambda: ready(index))
            assert await healthy_reply(1)

            initial_closed = signals["stream_closed"]
            async with client.stream("POST", routes[0], json=payload(stream=True)) as response:
                response.raise_for_status()
                iterator = response.aiter_lines()
                assert "fixture" in await anext(iterator)
                statuses = await asyncio.gather(*(client.post(routes[0], json=payload()) for _ in range(6)))
                observed = sorted(reply.status_code for reply in statuses)
                assert observed.count(503) >= 1 and 504 in observed
                record("overload", statuses=observed, lease_during_load=await leases())
            await wait_for(drained)
            assert signals["stream_closed"] == initial_closed + 1
            record("cancel", upstream_closed=True, leases=await leases(), pending=await pending())

            for name, script in (("redis", args.redis_control), ("postgres", args.postgres_control)):
                await control(script, "stop")
                try:
                    live, readiness, result = await asyncio.gather(
                        status(1, "/healthz"), status(1, "/readyz"), client.post(routes[1], json=payload()),
                    )
                    assert (live, readiness, result.status_code) == (200, 503, 503)
                finally:
                    await control(script, "start")
                await wait_for(lambda: ready(1))
                assert await healthy_reply(1)
                await wait_for(drained)
                record(name + "_outage", live=live, readiness=readiness, request=result.status_code,
                       recovered=True, leases=await leases(), pending=await pending())

            key = {"Idempotency-Key": "killed-worker"}
            crashed = payload(content="crash")
            inflight = asyncio.create_task(client.post(routes[0], json=crashed, headers=key))
            await wait_for(leases)
            assert await pending() == 1
            a.kill()
            await a.wait()
            await asyncio.gather(inflight, return_exceptions=True)
            initially = await leases()
            assert initially == 1
            began = time.monotonic()
            await wait_for(lambda: healthy_reply(1), deadline=12)
            recovered_s = time.monotonic() - began
            await spawn(0)
            await wait_for(lambda: ready(0))
            await wait_for(drained, deadline=32)
            retry = await client.post(routes[0], json=crashed, headers=key)
            status_db = await sql("SELECT status FROM ms_requests WHERE model=$1 AND outcome='lease_expired'", alias)
            stuck = await sql("SELECT budget FROM ms_requests WHERE model=$1 AND outcome='lease_expired'", alias)
            assert retry.status_code == 409 and status_db == "uncertain" and stuck == 8
            record("gateway_crash", lease_at_exit=initially, surviving_gateway_recovery_s=recovered_s,
                   pending=await pending(), leases=await leases(), restarted=True,
                   attempt=status_db, conservative_reserved_tokens=stuck, duplicate_status=retry.status_code)
        finally:
            for process in processes:
                if process.returncode is None:
                    process.terminate()
            for process in processes:
                await process.wait()
            await redis_client.aclose()
            server.should_exit = True
            await serving


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--postgres", required=True)
    p.add_argument("--redis", required=True)
    p.add_argument("--redis-control", required=True)
    p.add_argument("--postgres-control", required=True)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--base-port", type=int, default=18125)
    asyncio.run(main_run(p.parse_args()))


if __name__ == "__main__":
    main()
