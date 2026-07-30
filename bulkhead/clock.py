"""The injected :class:`Clock` — the keystone that makes timing testable.

Every time-dependent component in bulkhead (backoff sleeps, circuit-breaker
recovery windows, token-bucket refill, cache TTL, hedging delays) reads the
current time and sleeps *through a `Clock`*, never through :mod:`time` directly.
In production the gateway is wired with a :class:`SystemClock` (real monotonic
time, real sleep). In tests it is wired with a :class:`ManualClock` whose
virtual time only advances when the test says so — so the entire reliability
story (retry backoff sequences, a circuit tripping and recovering after exactly
``recovery_timeout`` seconds, a bucket refilling over a minute) is verified with
zero real sleeping and zero flakiness.

This is the same move the sibling repos make with record/replay and scripted
providers: push the one nondeterministic dependency behind a seam so everything
above it is pure and reproducible.
"""

from __future__ import annotations

import time
from typing import Protocol, runtime_checkable


@runtime_checkable
class Clock(Protocol):
    """A source of monotonic time and the ability to sleep.

    ``now()`` returns seconds from an arbitrary but fixed epoch (monotonic — it
    never goes backwards). ``sleep(seconds)`` blocks for that long. Components
    take a ``Clock`` so their timing is driven by whatever implementation is
    injected.
    """

    def now(self) -> float:
        """Return the current monotonic time in seconds."""
        ...

    def sleep(self, seconds: float) -> None:
        """Advance time by ``seconds`` (really, or virtually)."""
        ...


class SystemClock:
    """Real wall-behavior clock: :func:`time.monotonic` + :func:`time.sleep`.

    Monotonic (not ``time.time``) so backoff and recovery windows are immune to
    system-clock adjustments. This is the default for a live gateway.
    """

    def now(self) -> float:
        return time.monotonic()

    def sleep(self, seconds: float) -> None:
        if seconds > 0:
            time.sleep(seconds)


class ManualClock:
    """Deterministic virtual clock for tests — nothing ever really sleeps.

    Holds a virtual "now" that starts at ``start`` and only moves when advanced.
    :meth:`sleep` advances virtual time by the requested amount (so code under
    test that sleeps simply fast-forwards the clock), and :meth:`advance` lets a
    test push time forward explicitly to, say, cross a circuit's recovery
    window. ``slept`` records every sleep duration so tests can assert on the
    exact backoff sequence a :class:`~bulkhead.retry.RetryPolicy` produced.
    """

    def __init__(self, start: float = 0.0) -> None:
        self._now = float(start)
        self.slept: list[float] = []

    def now(self) -> float:
        return self._now

    def sleep(self, seconds: float) -> None:
        if seconds < 0:
            seconds = 0.0
        self.slept.append(seconds)
        self._now += seconds

    def advance(self, seconds: float) -> None:
        """Push virtual time forward without recording a sleep."""
        self._now += float(seconds)
