"""Concurrency checks backed by real PostgreSQL and Redis."""
import asyncio
import os
import uuid

import pytest

from modelserve.config import Settings
from modelserve.distributed import DistributedState
from modelserve.state import Rejected

PG = os.getenv("MODELSERVE_TEST_POSTGRES_URL")
REDIS = os.getenv("MODELSERVE_TEST_REDIS_URL")
pytestmark = pytest.mark.skipif(not PG or not REDIS, reason="Requires dedicated Redis and PostgreSQL")


def exercise(function, *, rate=100, quota=100, concurrency=2):
    async def scenario():
        prefix = uuid.uuid4().hex
        settings = Settings.model_validate({
            "models": {prefix: {"revision": "control", "concurrency": concurrency,
                                "endpoints": [{"base_url": "http://engine", "model": "demo"}]}},
            "requests_per_minute": rate, "daily_output_limit": quota,
        })
        states = [DistributedState(PG, REDIS, prefix, settings) for _ in range(2)]
        await asyncio.gather(*(state.open() for state in states))
        try:
            await function(*states, prefix)
        finally:
            await asyncio.gather(*(state.close() for state in states))

    asyncio.run(scenario())


def ident():
    return uuid.uuid4().hex


def test_cross_instance_idempotency_and_fenced_settlement():
    async def test(a, b, tenant):
        keys = [ident() for _ in range(12)]
        results = await asyncio.gather(
            *((a if i % 2 else b).start(tenant, "same", "digest", 10, tenant, key)
              for i, key in enumerate(keys)), return_exceptions=True,
        )
        winner, day = next((key, result[0]) for key, result in zip(keys, results)
                           if isinstance(result, tuple))
        conflicts = [result for result in results if isinstance(result, Rejected)]
        assert len(conflicts) == 11 and all(e.status == 409 for e in conflicts)
        body = {"completion": "done"}
        await a.finish(tenant, day, "same", 10, 2, body, winner, "ok", 9)
        await b.finish(tenant, day, "same", 10, 10, {}, winner, "ok", 13)
        assert await b.start(tenant, "same", "digest", 10, tenant, ident()) == (None, body)
        with pytest.raises(Rejected, match="different payload"):
            await b.start(tenant, "same", "another", 10, tenant, ident())
        async with b.pool.acquire() as conn:
            assert await conn.fetchval("SELECT reserved_and_billed FROM ms_usage WHERE tenant=$1", tenant) == 2
            assert await conn.fetchval("SELECT count(*) FROM ms_requests WHERE tenant=$1", tenant) == 1
            assert await conn.fetchval("SELECT input_tokens FROM ms_requests WHERE tenant=$1", tenant) == 9

    exercise(test)


def test_atomic_shared_rate_and_budget():
    async def concurrent(a, b, tenant, budget, expected):
        seconds, _ = await a.redis.time()
        if seconds % 60 >= 57:
            await asyncio.sleep(61 - seconds % 60)
        results = await asyncio.gather(*(
            (a if n % 2 else b).start(tenant, None, "", budget, tenant, ident())
            for n in range(10)
        ), return_exceptions=True)
        assert sum(isinstance(result, tuple) for result in results) == expected
        assert all(isinstance(x, tuple) or isinstance(x, Rejected) and x.status == 429 for x in results)
        async with a.pool.acquire() as conn:
            assert await conn.fetchval("SELECT reserved_and_billed FROM ms_usage WHERE tenant=$1", tenant) == expected * budget

    async def rate(a, b, tenant):
        await concurrent(a, b, tenant, 2, 5)

    async def quota(a, b, tenant):
        await concurrent(a, b, tenant, 3, 3)

    exercise(rate, rate=5)
    exercise(quota, quota=11)


def test_expired_worker_reservation_is_conservative():
    async def test(a, b, tenant):
        request_id = ident()
        day, _ = await a.start(tenant, "abandoned", "digest", 9, tenant, request_id)
        async with a.pool.acquire() as conn:
            await conn.execute("UPDATE ms_requests SET deadline=now()-interval '1 second' WHERE id=$1",
                               uuid.UUID(hex=request_id))
        await b.sweep()
        await a.finish(tenant, day, "abandoned", 9, 0, {}, request_id, "ok", 0)
        with pytest.raises(Rejected, match="uncertain completion"):
            await b.start(tenant, "abandoned", "digest", 9, tenant, ident())
        async with b.pool.acquire() as conn:
            record = await conn.fetchrow("SELECT status, outcome FROM ms_requests WHERE id=$1",
                                         uuid.UUID(hex=request_id))
            assert dict(record) == {"status": "uncertain", "outcome": "lease_expired"}
            assert await conn.fetchval("SELECT reserved_and_billed FROM ms_usage WHERE tenant=$1", tenant) == 9

    exercise(test)


def test_shared_slot_reacquired_after_worker_lease_expiration():
    async def test(a, b, model):
        await a.enter(model, "first", 0.1)
        with pytest.raises(Rejected, match="queue deadline"):
            await b.enter(model, "second", 0.06)
        await a.redis.zadd(f"{a.namespace}:slots:{model}", {"first": 1})
        await b.enter(model, "replacement", 0.2)
        await a.exit(model, "first")
        with pytest.raises(Rejected, match="queue deadline"):
            await a.enter(model, "third", 0.06)
        await b.exit(model, "replacement")
        await a.enter(model, "third", 0.2)

    exercise(test, concurrency=1)
