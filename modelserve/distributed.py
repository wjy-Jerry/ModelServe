"""Redis admission and PostgreSQL request accounting for multiple gateways."""
import asyncio
import json
import re
import uuid
from collections.abc import Callable

from .state import Rejected

SCHEMA = """
CREATE TABLE IF NOT EXISTS ms_models (
    alias text PRIMARY KEY, definition jsonb NOT NULL
);
CREATE TABLE IF NOT EXISTS ms_usage (
    tenant text NOT NULL, day date NOT NULL,
    reserved_and_billed bigint NOT NULL CHECK (reserved_and_billed >= 0),
    PRIMARY KEY (tenant, day)
);
CREATE TABLE IF NOT EXISTS ms_requests (
    id uuid PRIMARY KEY, tenant text NOT NULL, model text NOT NULL,
    day date NOT NULL, budget integer NOT NULL, created_at timestamptz NOT NULL DEFAULT now(),
    deadline timestamptz NOT NULL, completed_at timestamptz, outcome text,
    status text NOT NULL DEFAULT 'pending',
    output_tokens integer, input_tokens integer, response jsonb
);
CREATE INDEX IF NOT EXISTS ms_expiring_requests ON ms_requests (deadline)
    WHERE status = 'pending';
CREATE TABLE IF NOT EXISTS ms_idempotency (
    tenant text NOT NULL, key text NOT NULL, digest text NOT NULL,
    request_id uuid NOT NULL REFERENCES ms_requests(id), expires_at timestamptz NOT NULL,
    PRIMARY KEY (tenant, key)
);
CREATE INDEX IF NOT EXISTS ms_expiring_keys ON ms_idempotency (expires_at);
"""

RATE = """
local now = redis.call('TIME')
local minute = math.floor(tonumber(now[1]) / 60)
local key = KEYS[1] .. ':' .. minute
local current = tonumber(redis.call('GET', key) or '0')
if current >= tonumber(ARGV[1]) then return 0 end
if redis.call('INCR', key) == 1 then redis.call('EXPIRE', key, 120) end
return 1
"""

LEASE = """
local now = redis.call('TIME')
local epochMs = tonumber(now[1]) * 1000 + math.floor(tonumber(now[2]) / 1000)
redis.call('ZREMRANGEBYSCORE', KEYS[1], '-inf', epochMs)
if redis.call('ZCARD', KEYS[1]) >= tonumber(ARGV[1]) then return 0 end
redis.call('ZADD', KEYS[1], epochMs + tonumber(ARGV[3]), ARGV[2])
redis.call('PEXPIRE', KEYS[1], tonumber(ARGV[3]))
return 1
"""


class DistributedState:
    def __init__(self, pg_url, redis_url, namespace, settings):
        import asyncpg
        from redis import asyncio as redis_async
        from redis.exceptions import RedisError

        if not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", namespace):
            raise ValueError("Invalid MODELSERVE_NAMESPACE")
        self.asyncpg = asyncpg
        self.redis = redis_async.from_url(redis_url, socket_timeout=1, socket_connect_timeout=1)
        self.pool = None
        self.pg_url = pg_url
        self.namespace = namespace
        self.settings = settings
        self.errors = (asyncpg.PostgresError, asyncpg.InterfaceError, RedisError, OSError, TimeoutError)

    async def open(self):
        self.pool = await self.asyncpg.create_pool(
            self.pg_url, min_size=1, max_size=8, timeout=3, command_timeout=3,
            server_settings={"lock_timeout": "2000", "statement_timeout": "2800"},
        )
        try:
            async with self.pool.acquire(timeout=3) as db, db.transaction():
                # Two replicas can start before the tables exist.
                await db.execute("SELECT pg_advisory_xact_lock(907143122)")
                await db.execute(SCHEMA)
                for alias, model in self.settings.models.items():
                    definition = model.model_dump(mode="json")
                    await db.execute(
                        "INSERT INTO ms_models VALUES ($1, $2::jsonb) ON CONFLICT DO NOTHING",
                        alias, json.dumps(definition),
                    )
                    persisted = await db.fetchval("SELECT definition FROM ms_models WHERE alias=$1", alias)
                    if json.loads(persisted) != definition:
                        raise ValueError(f"Persisted model definition differs for {alias}")
            await self.redis.ping()
        except BaseException:
            await self.close()
            raise

    async def close(self):
        try:
            if self.pool:
                try:
                    await asyncio.wait_for(self.pool.close(), 4)
                except TimeoutError:
                    self.pool.terminate()
        finally:
            await self.redis.aclose()

    async def health(self):
        async def pg():
            async with self.pool.acquire(timeout=1) as db:
                await db.fetchval("SELECT 1", timeout=1)

        try:
            await asyncio.gather(pg(), self.redis.ping())
            return True
        except self.errors:
            return False

    async def start(self, tenant, key, digest, budget, model, request_id):
        async with self.pool.acquire(timeout=3) as db, db.transaction():
            if key:
                lock_key = json.dumps([tenant, key], ensure_ascii=False)
                await db.execute("SELECT pg_advisory_xact_lock(hashtextextended($1, 0))", lock_key)
                row = await db.fetchrow(
                    """SELECT k.digest, r.response, r.status, r.deadline > now() AS active
                       FROM ms_idempotency k JOIN ms_requests r ON r.id=k.request_id
                       WHERE k.tenant=$1 AND k.key=$2 AND k.expires_at>now()""", tenant, key
                )
                if row:
                    if row["digest"] != digest:
                        raise Rejected(409, "Idempotency key was used with a different payload")
                    if row["status"] == "success":
                        return None, json.loads(row["response"])
                    if row["status"] == "pending" and row["active"]:
                        raise Rejected(409, "Request with this idempotency key is in flight")
                    raise Rejected(409, "The earlier attempt has an uncertain completion state")
            granted = await self.redis.eval(RATE, 1, f"{self.namespace}:rate:{tenant}",
                                            self.settings.requests_per_minute)
            if not granted:
                raise Rejected(429, "Request rate limit exceeded")
            day = await db.fetchval("SELECT (now() AT TIME ZONE 'UTC')::date")
            if budget > self.settings.daily_output_limit:
                raise Rejected(429, "Daily output token quota exceeded")
            reserved = await db.fetchval(
                """INSERT INTO ms_usage VALUES ($1, $2, $3)
                   ON CONFLICT (tenant, day) DO UPDATE
                       SET reserved_and_billed=ms_usage.reserved_and_billed + excluded.reserved_and_billed
                   WHERE ms_usage.reserved_and_billed + excluded.reserved_and_billed <= $4
                   RETURNING reserved_and_billed""",
                tenant, day, budget, self.settings.daily_output_limit,
            )
            if reserved is None:
                raise Rejected(429, "Daily output token quota exceeded")
            identity = uuid.UUID(hex=request_id)
            await db.execute(
                """INSERT INTO ms_requests(id, tenant, model, day, budget, deadline)
                   VALUES ($1, $2, $3, $4, $5, now() + $6 * interval '1 second')""",
                identity, tenant, model, day, budget,
                self.settings.queue_timeout + self.settings.request_timeout + 10,
            )
            if key:
                await db.execute(
                    """INSERT INTO ms_idempotency VALUES ($1, $2, $3, $4, now() + $5 * interval '1 second')
                       ON CONFLICT (tenant, key) DO UPDATE SET digest=excluded.digest,
                           request_id=excluded.request_id, expires_at=excluded.expires_at
                       WHERE ms_idempotency.expires_at <= now()""",
                    tenant, key, digest, identity, self.settings.idempotency_ttl,
                )
            return day, None

    async def finish(self, tenant, _day, key, _budget, billed, response, request_id, outcome, input_tokens):
        identity = uuid.UUID(hex=request_id)
        async with self.pool.acquire(timeout=3) as db, db.transaction():
            # Follow the same lock order as start. Crash-expired and duplicate
            # callbacks cannot change the ledger or replace a newer replay.
            if key:
                lock_key = json.dumps([tenant, key], ensure_ascii=False)
                await db.execute("SELECT pg_advisory_xact_lock(hashtextextended($1, 0))", lock_key)
            row = await db.fetchrow(
                """UPDATE ms_requests SET completed_at=now(), outcome=$2, output_tokens=$3,
                       input_tokens=$4, response=$5::jsonb, status=$6
                   WHERE id=$1 AND status='pending' AND deadline>now()
                   RETURNING day, budget""",
                identity, outcome, billed, input_tokens,
                json.dumps(response) if key and response is not None else None,
                "success" if outcome == "ok" else ("uncertain" if billed > 0 else "failed"),
            )
            if row:
                await db.execute(
                    """UPDATE ms_usage SET reserved_and_billed=reserved_and_billed + $3
                       WHERE tenant=$1 AND day=$2""", tenant, row["day"], billed - row["budget"]
                )
                if key and response is None and not billed:
                    await db.execute("DELETE FROM ms_idempotency WHERE tenant=$1 AND key=$2 AND request_id=$3",
                                     tenant, key, identity)

    async def sweep(self):
        async with self.pool.acquire(timeout=3) as db, db.transaction():
            await db.execute(
                """UPDATE ms_requests SET status='uncertain', outcome='lease_expired', completed_at=now()
                   WHERE status='pending' AND deadline <= now()"""
            )
            await db.execute("DELETE FROM ms_idempotency WHERE expires_at <= now()")
            await db.execute(
                """UPDATE ms_requests r SET response=NULL WHERE response IS NOT NULL AND NOT EXISTS
                   (SELECT 1 FROM ms_idempotency k WHERE k.request_id=r.id)"""
            )

    async def enter(self, model, request_id, remaining):
        deadline = asyncio.get_running_loop().time() + max(0, remaining)
        limit = self.settings.models[model].concurrency
        lease_millis = int((self.settings.request_timeout + 5) * 1000)
        while True:
            granted = await self.redis.eval(LEASE, 1, f"{self.namespace}:slots:{model}",
                                            limit, request_id, lease_millis)
            if granted:
                return
            left = deadline - asyncio.get_running_loop().time()
            if left <= 0:
                raise Rejected(504, "Shared inference queue deadline exceeded")
            await asyncio.sleep(min(0.025, left))

    async def exit(self, model, request_id):
        await self.redis.zrem(f"{self.namespace}:slots:{model}", request_id)


def distributed_from_env(settings, env: Callable[[str], str | None]):
    pg, redis = env("MODELSERVE_POSTGRES_URL"), env("MODELSERVE_REDIS_URL")
    if bool(pg) != bool(redis):
        raise ValueError("Set MODELSERVE_POSTGRES_URL and MODELSERVE_REDIS_URL together")
    if pg and redis:
        return DistributedState(pg, redis, env("MODELSERVE_NAMESPACE") or "modelserve", settings)
    return None
