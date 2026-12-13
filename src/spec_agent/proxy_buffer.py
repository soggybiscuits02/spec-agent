"""Bounded single-consumer tee buffer for speculative HTTP response bodies."""

from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable
from time import perf_counter


class BufferLimitExceeded(RuntimeError):
    """Raised when an unconsumed candidate response exceeds its RAM budget."""


class BufferAborted(RuntimeError):
    """Raised to a candidate reader when its speculative stream is discarded."""


class InFlightSSEBuffer:
    """Publish body bytes to a later verified reader, then stream live bytes.

    The buffer stores raw HTTP response-body bytes (which can include the
    upstream's chunked framing), not parsed model content. It is single-consumer
    and bounded by currently queued bytes. A slow or absent consumer cannot
    cause unbounded memory growth. ``abort`` wakes the reader with an error;
    the owner is responsible for cancelling/closing the upstream transport.
    """

    def __init__(
        self,
        *,
        max_buffer_bytes: int = 2 * 1024 * 1024,
        on_abort: Callable[[], Awaitable[None]] | None = None,
    ) -> None:
        if type(max_buffer_bytes) is not int or max_buffer_bytes < 1:
            raise ValueError("max_buffer_bytes must be a positive integer")
        self.max_buffer_bytes = max_buffer_bytes
        self._on_abort = on_abort
        self._condition = asyncio.Condition()
        self._chunks: deque[bytes] = deque()
        self._queued_bytes = 0
        self._finished = False
        self._error: BaseException | None = None
        self.first_byte_at: float | None = None
        self.finished_at: float | None = None
        self._reader_claimed = False

    @property
    def done(self) -> bool:
        return self._finished

    @property
    def queued_bytes(self) -> int:
        return self._queued_bytes

    @property
    def error(self) -> BaseException | None:
        return self._error

    async def feed(self, chunk: bytes) -> None:
        if not isinstance(chunk, bytes):
            raise TypeError("buffer chunks must be bytes")
        if not chunk:
            return
        async with self._condition:
            if self._finished:
                raise RuntimeError("cannot feed a finished buffer")
            if self._queued_bytes + len(chunk) > self.max_buffer_bytes:
                raise BufferLimitExceeded("speculative response buffer limit exceeded")
            if self.first_byte_at is None:
                self.first_byte_at = perf_counter()
            self._chunks.append(chunk)
            self._queued_bytes += len(chunk)
            self._condition.notify_all()

    async def finish(self) -> None:
        async with self._condition:
            if not self._finished:
                self._finished = True
                self.finished_at = perf_counter()
                self._condition.notify_all()

    async def fail(self, error: BaseException) -> None:
        async with self._condition:
            if not self._finished:
                self._error = error
                self._finished = True
                self.finished_at = perf_counter()
                self._condition.notify_all()

    async def abort(self, reason: str = "candidate no longer needed") -> None:
        if self._on_abort is not None:
            try:
                await self._on_abort()
            except Exception:
                # Cancellation must remain best-effort and must not mask the
                # caller's fail-open path or reveal control-plane details.
                pass
        async with self._condition:
            self._chunks.clear()
            self._queued_bytes = 0
            if not self._finished:
                self._error = BufferAborted(reason)
                self._finished = True
                self.finished_at = perf_counter()
            self._condition.notify_all()

    async def iter_chunks(self) -> AsyncIterator[bytes]:
        async with self._condition:
            if self._reader_claimed:
                raise RuntimeError("InFlightSSEBuffer supports one reader")
            self._reader_claimed = True
        while True:
            async with self._condition:
                await self._condition.wait_for(
                    lambda: bool(self._chunks) or self._finished
                )
                if self._chunks:
                    chunk = self._chunks.popleft()
                    self._queued_bytes -= len(chunk)
                    self._condition.notify_all()
                elif self._error is not None:
                    raise self._error
                else:
                    return
            yield chunk
