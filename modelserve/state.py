"""SQLite transactions for rate limits, daily output reservations and replays."""
import json
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path


class Rejected(Exception):
    def __init__(self, status, message):
        self.status = status
        super().__init__(message)


class Ledger:
    def __init__(self, path, settings):
        self.path = path
        self.settings = settings
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript("""
                CREATE TABLE IF NOT EXISTS rate (
                    user TEXT, minute INTEGER, count INTEGER, PRIMARY KEY(user, minute));
                CREATE TABLE IF NOT EXISTS usage (
                    user TEXT, day INTEGER, count INTEGER, PRIMARY KEY(user, day));
                CREATE TABLE IF NOT EXISTS replay (
                    user TEXT, key TEXT, digest TEXT, expires REAL, body TEXT,
                    PRIMARY KEY(user, key));
            """)

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path, timeout=2)
        try:
            with db:
                yield db
        finally:
            db.close()

    def start(self, user, key, digest, budget):
        now = time.time()
        minute, day = int(now // 60), int(now // 86_400)
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("DELETE FROM rate WHERE minute < ?", (minute,))
            db.execute("DELETE FROM replay WHERE expires <= ?", (now,))
            if key:
                row = db.execute(
                    "SELECT digest, body FROM replay WHERE user=? AND key=?", (user, key)
                ).fetchone()
                if row:
                    if row[0] != digest:
                        raise Rejected(409, "Idempotency key was used with a different payload")
                    if row[1] is None:
                        raise Rejected(409, "Request with this idempotency key is in flight")
                    return day, json.loads(row[1])
            current = db.execute(
                "SELECT count FROM rate WHERE user=? AND minute=?", (user, minute)
            ).fetchone()
            if current and current[0] >= self.settings.requests_per_minute:
                raise Rejected(429, "Request rate limit exceeded")
            used = db.execute(
                "SELECT count FROM usage WHERE user=? AND day=?", (user, day)
            ).fetchone()
            if (used[0] if used else 0) + budget > self.settings.daily_output_limit:
                raise Rejected(429, "Daily output token quota exceeded")
            db.execute(
                """INSERT INTO rate VALUES (?, ?, 1)
                   ON CONFLICT(user, minute) DO UPDATE SET count=count+1""", (user, minute)
            )
            db.execute(
                """INSERT INTO usage VALUES (?, ?, ?)
                   ON CONFLICT(user, day) DO UPDATE SET count=count+excluded.count""",
                (user, day, budget),
            )
            if key:
                db.execute(
                    "INSERT INTO replay VALUES (?, ?, ?, ?, NULL)",
                    (user, key, digest, now + self.settings.idempotency_ttl),
                )
        return day, None

    def finish(self, user, day, key, budget, billed, response):
        with self.connect() as db:
            db.execute(
                "UPDATE usage SET count=count+? WHERE user=? AND day=?",
                (billed - budget, user, day),
            )
            if key and response is not None:
                db.execute(
                    "UPDATE replay SET body=? WHERE user=? AND key=?",
                    (json.dumps(response), user, key),
                )
            elif key:
                db.execute("DELETE FROM replay WHERE user=? AND key=?", (user, key))
