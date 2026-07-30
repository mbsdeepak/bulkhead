"""Retry with exponential backoff and full jitter, driven by an injected Clock.

A single flaky call is turned into a persistent one by retrying it — but naively
retrying stampedes a struggling backend and synchronizes clients into thundering
herds. So the backoff here is *exponential with full jitter* (per the classic
AWS Architecture Blog treatment): the nominal delay for attempt ``n`` grows as
``base_delay * multiplier**n`` (capped at ``max_delay``), and the actual sleep is
drawn uniformly from ``[0, nominal]``. Full jitter is what de-correlates retriers.

Two properties keep this testable:

- The jitter uses an **injected** ``random.Random(seed)``, so a seeded test sees
  the exact same "random" backoff sequence every run.
- The sleeps go through an injected :class:`~bulkhead.clock.Clock`, so a
  :class:`~bulkhead.clock.ManualClock` records the sequence without real waiting.

Only :func:`bulkhead.errors.is_retryable` failures are retried. A
:class:`~bulkhead.errors.RateLimitedError` that carries a ``retry_after`` is
honored (capped at ``max_delay``) in preference to computed backoff — obey the
server before guessing.
"""

from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import dataclass
from typing import TypeVar

from .clock import Clock
from .errors import RateLimitedError, is_retryable

T = TypeVar("T")


@dataclass(frozen=True)
class RetryPolicy:
    """Backoff configuration.

    ``max_attempts`` is the total number of tries (not extra retries): 1 means
    "no retry". ``base_delay`` is the attempt-0 nominal delay; each subsequent
    attempt multiplies by ``multiplier`` up to ``max_delay``.
    """

    max_attempts: int = 3
    base_delay: float = 0.5
    max_delay: float = 30.0
    multiplier: float = 2.0

    def nominal_delay(self, attempt: int) -> float:
        """Uncapped-then-capped exponential delay for a zero-based ``attempt``."""
        raw = self.base_delay * (self.multiplier**attempt)
        return min(raw, self.max_delay)


@dataclass
class RetryStats:
    """Records how a retried call unfolded, for the router's observability."""

    attempts: int = 0


def call_with_retry(
    fn: Callable[[], T],
    policy: RetryPolicy,
    clock: Clock,
    rng: random.Random,
    *,
    stats: RetryStats | None = None,
) -> T:
    """Call ``fn`` with retry/backoff, returning its result or re-raising.

    Retries only when :func:`bulkhead.errors.is_retryable` is true for the raised
    exception. Between attempts it sleeps ``uniform(0, delay)`` via ``clock``,
    where ``delay`` is the server's ``Retry-After`` (if the error carries one,
    capped at ``max_delay``) or the policy's exponential backoff. On the final
    attempt — or on a non-retryable error — the exception propagates unchanged.
    ``stats.attempts`` (if provided) is updated with the number of tries made.
    """
    last_exc: BaseException | None = None
    for attempt in range(policy.max_attempts):
        if stats is not None:
            stats.attempts = attempt + 1
        try:
            return fn()
        except BaseException as exc:  # noqa: BLE001 — re-raised below if not retryable.
            last_exc = exc
            is_last = attempt == policy.max_attempts - 1
            if is_last or not is_retryable(exc):
                raise
            clock.sleep(_delay_for(exc, attempt, policy, rng))
    # Unreachable in practice: the loop either returns or raises. Kept for typing.
    assert last_exc is not None
    raise last_exc


def _delay_for(
    exc: BaseException, attempt: int, policy: RetryPolicy, rng: random.Random
) -> float:
    """Full-jitter backoff, or a capped honored ``Retry-After`` when present."""
    if isinstance(exc, RateLimitedError) and exc.retry_after is not None:
        return min(exc.retry_after, policy.max_delay)
    return rng.uniform(0.0, policy.nominal_delay(attempt))


__all__ = ["RetryPolicy", "RetryStats", "call_with_retry"]
