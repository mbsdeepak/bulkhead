"""Circuit breaker — fail fast to protect a struggling backend.

When a target starts failing, hammering it with retries makes things worse and
ties up the caller. A circuit breaker watches the failure stream and, past a
threshold, *opens*: subsequent calls fail immediately with
:class:`~bulkhead.errors.CircuitOpenError` instead of hitting the backend. After
a ``recovery_timeout`` it moves to HALF_OPEN and lets a trickle of probe calls
through; enough successes close it again, a single failure re-opens it.

States (a :class:`StrEnum`):

- **CLOSED** — normal. Count consecutive failures; at ``failure_threshold`` trip
  to OPEN.
- **OPEN** — reject everything until ``recovery_timeout`` has elapsed since the
  trip (measured on the injected :class:`~bulkhead.clock.Clock`), then allow the
  next call as a probe → HALF_OPEN.
- **HALF_OPEN** — allow up to ``half_open_max_calls`` probes. ``success_threshold``
  successes → CLOSED; any failure → OPEN (and the recovery clock restarts).

All timing is on the injected clock, so every transition is driven deterministically
by a :class:`~bulkhead.clock.ManualClock` in tests. Each target
(provider+model) gets its own breaker via :class:`CircuitRegistry`, so one sick
backend never trips another.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import TypeVar

from .clock import Clock
from .errors import CircuitOpenError

T = TypeVar("T")


class CircuitState(StrEnum):
    """The three breaker states."""

    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


@dataclass(frozen=True)
class CircuitConfig:
    """Breaker tuning.

    ``failure_threshold`` consecutive failures trip CLOSED→OPEN.
    ``recovery_timeout`` seconds in OPEN before a probe is allowed.
    ``half_open_max_calls`` bounds concurrent probes in HALF_OPEN.
    ``success_threshold`` probe successes close the breaker.
    """

    failure_threshold: int = 5
    recovery_timeout: float = 30.0
    half_open_max_calls: int = 1
    success_threshold: int = 1


class CircuitBreaker:
    """A single deterministic circuit breaker keyed to one target.

    Drive it either with the explicit :meth:`allow` / :meth:`record_success` /
    :meth:`record_failure` protocol, or with :meth:`call` which wraps a callable
    and does the bookkeeping. It never sleeps — it only *reads* the clock to
    decide whether the recovery window has elapsed — so it composes cleanly with
    the retry policy (which owns the sleeping).
    """

    def __init__(self, config: CircuitConfig, clock: Clock, *, name: str = "") -> None:
        self.config = config
        self.name = name
        self._clock = clock
        self._state = CircuitState.CLOSED
        self._failures = 0
        self._successes = 0
        self._opened_at = 0.0
        self._half_open_calls = 0
        self.trips = 0  # observability: how many times we went CLOSED/HALF→OPEN.

    @property
    def state(self) -> CircuitState:
        """Current state, re-evaluated so an elapsed OPEN reports as HALF_OPEN."""
        self._maybe_half_open()
        return self._state

    def _maybe_half_open(self) -> None:
        if (
            self._state is CircuitState.OPEN
            and self._clock.now() - self._opened_at >= self.config.recovery_timeout
        ):
            self._state = CircuitState.HALF_OPEN
            self._half_open_calls = 0
            self._successes = 0

    def allow(self) -> bool:
        """Whether a call may proceed *right now* (advances OPEN→HALF_OPEN)."""
        self._maybe_half_open()
        if self._state is CircuitState.OPEN:
            return False
        if self._state is CircuitState.HALF_OPEN:
            if self._half_open_calls >= self.config.half_open_max_calls:
                return False
            self._half_open_calls += 1
        return True

    def record_success(self) -> None:
        """Register a successful call and maybe close the breaker."""
        if self._state is CircuitState.HALF_OPEN:
            self._successes += 1
            if self._successes >= self.config.success_threshold:
                self._close()
        else:
            self._failures = 0

    def record_failure(self) -> None:
        """Register a failed call and maybe trip the breaker."""
        if self._state is CircuitState.HALF_OPEN:
            self._trip()
            return
        self._failures += 1
        if self._failures >= self.config.failure_threshold:
            self._trip()

    def call(self, fn: Callable[[], T]) -> T:
        """Run ``fn`` under the breaker.

        Raises :class:`~bulkhead.errors.CircuitOpenError` without calling ``fn``
        when the breaker won't admit the call. Otherwise records the outcome and
        propagates ``fn``'s return value or exception.
        """
        if not self.allow():
            raise CircuitOpenError(f"circuit open for {self.name or 'target'}")
        try:
            result = fn()
        except BaseException:
            self.record_failure()
            raise
        self.record_success()
        return result

    def _trip(self) -> None:
        self._state = CircuitState.OPEN
        self._opened_at = self._clock.now()
        self._failures = 0
        self._successes = 0
        self._half_open_calls = 0
        self.trips += 1

    def _close(self) -> None:
        self._state = CircuitState.CLOSED
        self._failures = 0
        self._successes = 0
        self._half_open_calls = 0


class CircuitRegistry:
    """One :class:`CircuitBreaker` per target key, lazily created.

    A shared config and clock are used for every breaker unless overridden. The
    router asks the registry for ``get(target_key)`` so each provider/model pair
    fails independently.
    """

    def __init__(self, config: CircuitConfig, clock: Clock) -> None:
        self._config = config
        self._clock = clock
        self._breakers: dict[str, CircuitBreaker] = {}

    def get(self, key: str) -> CircuitBreaker:
        breaker = self._breakers.get(key)
        if breaker is None:
            breaker = CircuitBreaker(self._config, self._clock, name=key)
            self._breakers[key] = breaker
        return breaker

    def __iter__(self):
        return iter(self._breakers.items())


__all__ = [
    "CircuitState",
    "CircuitConfig",
    "CircuitBreaker",
    "CircuitRegistry",
]
