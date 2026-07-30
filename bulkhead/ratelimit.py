"""Per-key rate limiting via deterministic token buckets.

A backend that 429s under load is best protected *before* the request leaves the
gateway. bulkhead enforces two limits per key: requests-per-minute (RPM) and
tokens-per-minute (TPM). Each is a :class:`TokenBucket` — a classic leaky/token
bucket that refills continuously at ``refill_rate`` tokens/second up to
``capacity``, so it permits short bursts up to the bucket size while bounding the
long-run rate.

Refill is computed from elapsed time on the injected :class:`~bulkhead.clock.Clock`
(``level += elapsed * refill_rate``), never from a background thread, so the
whole thing is deterministic: a :class:`~bulkhead.clock.ManualClock` advanced by
30 virtual seconds refills exactly ``30 * refill_rate`` tokens.

Two modes: in :class:`Mode.BLOCK` the limiter sleeps on the clock until capacity
is available (bounded by ``max_wait``); in :class:`Mode.RAISE` it fails fast with
:class:`~bulkhead.errors.RateLimitExceededError`. A request needs *both* the RPM
bucket (1 request token) and the TPM bucket (its estimated token cost).
"""

from __future__ import annotations

from enum import StrEnum

from .clock import Clock
from .errors import RateLimitExceededError


class Mode(StrEnum):
    """What to do when a key is out of capacity."""

    BLOCK = "block"  # sleep on the clock until capacity, up to max_wait
    RAISE = "raise"  # fail fast with RateLimitExceededError


class TokenBucket:
    """A continuously-refilling token bucket over virtual time.

    Starts full. :meth:`take` deducts ``amount`` tokens if available (returning
    ``True``); :meth:`time_until` reports how long until ``amount`` tokens will
    have refilled. All time comes from the injected clock, so behavior is exact
    and reproducible.
    """

    def __init__(self, capacity: float, refill_rate: float, clock: Clock) -> None:
        self.capacity = float(capacity)
        self.refill_rate = float(refill_rate)
        self._clock = clock
        self._level = float(capacity)
        self._last = clock.now()

    def _refill(self) -> None:
        now = self._clock.now()
        elapsed = now - self._last
        if elapsed > 0:
            self._level = min(self.capacity, self._level + elapsed * self.refill_rate)
            self._last = now

    @property
    def level(self) -> float:
        """Current token level (refilled to *now* before reading)."""
        self._refill()
        return self._level

    def take(self, amount: float) -> bool:
        """Deduct ``amount`` tokens if available; return whether it succeeded."""
        self._refill()
        if self._level >= amount:
            self._level -= amount
            return True
        return False

    def time_until(self, amount: float) -> float:
        """Seconds until ``amount`` tokens are available (0 if already, inf if impossible)."""
        self._refill()
        if self._level >= amount:
            return 0.0
        if self.refill_rate <= 0:
            return float("inf")
        return (amount - self._level) / self.refill_rate


class RateLimiter:
    """Per-key RPM + TPM enforcement built from two buckets per key.

    ``rpm`` and ``tpm`` are the sustained limits; the bucket capacities default
    to the per-minute limit (so a full minute's worth may burst) and refill at
    ``limit / 60`` per second. ``acquire(key, tokens)`` must pass *both* buckets;
    in ``BLOCK`` mode it sleeps until the later of the two is ready (bounded by
    ``max_wait``), in ``RAISE`` mode it raises if either is short.
    """

    def __init__(
        self,
        clock: Clock,
        *,
        rpm: float = 60.0,
        tpm: float = 100_000.0,
        mode: Mode = Mode.BLOCK,
        max_wait: float = 60.0,
        burst_rpm: float | None = None,
        burst_tpm: float | None = None,
    ) -> None:
        self._clock = clock
        self.rpm = rpm
        self.tpm = tpm
        self.mode = mode
        self.max_wait = max_wait
        self._rpm_cap = burst_rpm if burst_rpm is not None else rpm
        self._tpm_cap = burst_tpm if burst_tpm is not None else tpm
        self._req: dict[str, TokenBucket] = {}
        self._tok: dict[str, TokenBucket] = {}
        self.waited = 0.0  # observability: total virtual seconds spent blocking.

    def _buckets(self, key: str) -> tuple[TokenBucket, TokenBucket]:
        if key not in self._req:
            self._req[key] = TokenBucket(self._rpm_cap, self.rpm / 60.0, self._clock)
            self._tok[key] = TokenBucket(self._tpm_cap, self.tpm / 60.0, self._clock)
        return self._req[key], self._tok[key]

    def acquire(self, key: str, tokens: float = 0.0) -> None:
        """Reserve 1 request + ``tokens`` for ``key``, blocking or raising.

        On success both buckets are debited. In ``BLOCK`` mode the limiter may
        sleep up to ``max_wait`` seconds (virtual) waiting for refill; if the
        needed capacity still would not arrive within ``max_wait`` it raises
        :class:`~bulkhead.errors.RateLimitExceededError` rather than sleeping
        unboundedly.
        """
        req, tok = self._buckets(key)

        if self.mode is Mode.RAISE:
            if req.time_until(1.0) > 0 or tok.time_until(tokens) > 0:
                raise RateLimitExceededError(f"rate limit exceeded for key {key!r}")
            req.take(1.0)
            tok.take(tokens)
            return

        # BLOCK mode: wait for the later of the two buckets, bounded by max_wait.
        wait = max(req.time_until(1.0), tok.time_until(tokens))
        if wait == float("inf") or wait > self.max_wait:
            raise RateLimitExceededError(
                f"rate limit for key {key!r}: need {wait:.3f}s > max_wait {self.max_wait}s"
            )
        if wait > 0:
            self._clock.sleep(wait)
            self.waited += wait
        req.take(1.0)
        tok.take(tokens)


__all__ = ["Mode", "TokenBucket", "RateLimiter"]
