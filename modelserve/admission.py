"""Process-local FIFO admission and per-upstream circuit state."""
import asyncio
import time
from collections import deque

from .state import Rejected


class Admission:
    def __init__(self, limit, queue):
        self.limit = limit
        self.queue = queue
        self.active = 0
        self.waiters = deque()

    async def acquire(self, timeout):
        if self.active < self.limit:
            self.active += 1
            return
        if len(self.waiters) >= self.queue:
            raise Rejected(503, "Inference queue is full")
        waiter = asyncio.get_running_loop().create_future()
        self.waiters.append(waiter)
        try:
            # A nested wait_for can swallow caller cancellation on Python 3.11
            # when release has just fulfilled the waiter.
            async with asyncio.timeout(timeout):
                await waiter
        except (TimeoutError, asyncio.CancelledError) as error:
            if waiter in self.waiters:
                self.waiters.remove(waiter)
            elif waiter.done() and not waiter.cancelled():
                self.release()
            if isinstance(error, TimeoutError):
                raise Rejected(504, "Inference queue deadline exceeded") from error
            raise

    def release(self):
        while self.waiters:
            waiter = self.waiters.popleft()
            if not waiter.done():
                waiter.set_result(None)
                return
        self.active -= 1


class Circuit:
    def __init__(self, threshold, reset):
        self.threshold = threshold
        self.reset = reset
        self.failures = 0
        self.until = 0.0
        self.probe = False
        self.epoch = 0

    def claim(self):
        if self.until == 0:
            return self.epoch
        if self.probe or time.monotonic() < self.until:
            return None
        self.probe = True
        return self.epoch

    def complete(self, ticket, ok):
        if ticket != self.epoch:
            return
        trial = self.probe
        self.probe = False
        if ok:
            self.failures = 0
            self.until = 0
        elif ok is False:
            self.failures += 1
            if trial or self.failures >= self.threshold:
                self.until = time.monotonic() + self.reset
                self.epoch += 1
