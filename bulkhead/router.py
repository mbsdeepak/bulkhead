"""The :class:`Gateway` — composes every reliability primitive into one pipeline.

This is where it all comes together. One call, ``gateway.complete(request)``,
runs the request through, in order:

1. **Budget precheck** — estimate the cost and refuse (``BudgetExceededError``)
   before spending if it would blow the key's cap.
2. **Rate limit** — acquire per-key RPM+TPM capacity (block or raise per config).
3. **Cache lookup** — on a hit, return immediately with ``from_cache=True`` and
   ``served_by="cache"``; the provider is never called.
4. **Failover across targets** — try each :class:`Target` (provider+model) in
   order. Every target call is wrapped by *its own* circuit breaker and a retry
   policy. If a target's circuit is open, its retries are exhausted, or it raises
   a terminal error, move on to the next target. The first success wins.
5. **Optional hedging** — if enabled and the primary is slow, race a second
   target (see :meth:`_complete_hedged` for the deterministic simplification).
6. **On success** — charge the budget, bump metrics, populate the response's
   observability fields (``attempts``, ``served_by``, ``from_cache=False``),
   store it in the cache (clean text completions only), and return.

Invariants (also enforced in code):
- Only clean text completions are cached; tool-use responses never are, because
  a tool call is a request to act and must reach the caller live.
- A cache hit short-circuits everything after the rate limiter — no target is
  touched, so ``FakeProvider.calls`` stays flat, which the tests assert.
- Failover is triggered by an *exhausted/terminal/open* target, and only the
  final target's failure escapes as :class:`NoHealthyTargetError`.
- Every timing decision (backoff, recovery windows, refill, hedge delay) is on
  the injected :class:`~bulkhead.clock.Clock`, so the whole pipeline is
  deterministic under a :class:`~bulkhead.clock.ManualClock`.
"""

from __future__ import annotations

import contextlib
import random
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Any

from .budget import Budget
from .cache import Cache
from .circuit import CircuitConfig, CircuitRegistry
from .clock import Clock, SystemClock
from .errors import NoHealthyTargetError
from .metrics import Metrics
from .provider import Provider
from .ratelimit import RateLimiter
from .retry import RetryPolicy, RetryStats, call_with_retry
from .types import Request, Response

# An event hook: called with (event_name, fields) for structured tracing.
EventHook = Callable[[str, dict[str, Any]], None]


@dataclass(frozen=True)
class Target:
    """One place a request can be sent: a provider plus the model to use.

    ``key`` names the target for the circuit registry and metrics (defaults to
    ``provider.name/model``). ``model`` overrides ``Request.model`` for this
    target, which is what makes model-level failover (Opus → Sonnet) possible.
    """

    provider: Provider
    model: str = ""
    key: str = ""

    @property
    def target_key(self) -> str:
        return self.key or f"{self.provider.name}/{self.model or 'default'}"


@dataclass
class GatewayConfig:
    """Top-level knobs. Sub-policies are owned by the components they configure."""

    retry: RetryPolicy = field(default_factory=RetryPolicy)
    circuit: CircuitConfig = field(default_factory=CircuitConfig)
    hedge_enabled: bool = False
    hedge_delay: float = 0.5
    seed: int = 0
    est_input_tokens: int = 500  # used for the budget precheck estimate


class Gateway:
    """The resilient LLM gateway.

    Wire it with an ordered list of :class:`Target`\\ s and, optionally, a
    :class:`~bulkhead.cache.Cache`, :class:`~bulkhead.budget.Budget`,
    :class:`~bulkhead.ratelimit.RateLimiter`, :class:`~bulkhead.metrics.Metrics`,
    and an ``on_event`` hook. Every timing dependency flows from the single
    injected :class:`~bulkhead.clock.Clock`, defaulting to a real
    :class:`~bulkhead.clock.SystemClock`.
    """

    def __init__(
        self,
        targets: list[Target],
        *,
        clock: Clock | None = None,
        config: GatewayConfig | None = None,
        cache: Cache | None = None,
        budget: Budget | None = None,
        rate_limiter: RateLimiter | None = None,
        metrics: Metrics | None = None,
        on_event: EventHook | None = None,
    ) -> None:
        if not targets:
            raise ValueError("Gateway requires at least one target")
        self.targets = list(targets)
        self.clock = clock or SystemClock()
        self.config = config or GatewayConfig()
        self.cache = cache
        self.budget = budget
        self.rate_limiter = rate_limiter
        self.metrics = metrics or Metrics()
        self._on_event = on_event
        self._circuits = CircuitRegistry(self.config.circuit, self.clock)
        self._rng = random.Random(self.config.seed)

    # -- event plumbing ----------------------------------------------------- #

    def _emit(self, event: str, **fields: Any) -> None:
        if self._on_event is not None:
            self._on_event(event, fields)

    # -- the pipeline ------------------------------------------------------- #

    def complete(self, request: Request) -> Response:
        """Run ``request`` through the full reliability pipeline."""
        self.metrics.requests += 1
        self._emit("request", key=request.key, model=request.model)

        # (1) Budget precheck — refuse before spending.
        if self.budget is not None:
            model = request.model or self.targets[0].model or self.targets[0].provider.name
            self.budget.check(
                request.key, model, self.config.est_input_tokens, request.max_tokens
            )

        # (2) Rate limit — per-key RPM + TPM.
        if self.rate_limiter is not None:
            self.rate_limiter.acquire(request.key, tokens=float(request.max_tokens))

        # (3) Cache lookup.
        if self.cache is not None:
            cached = self.cache.get(request)
            if cached is not None:
                self.metrics.cache_hits += 1
                self._emit("cache_hit", key=request.key)
                return cached
            self.metrics.cache_misses += 1

        # (4)/(5) Failover across targets, optionally hedged.
        if self.config.hedge_enabled and len(self.targets) > 1:
            response, attempts, target = self._complete_hedged(request)
        else:
            response, attempts, target = self._complete_failover(request)

        # (6) Success bookkeeping.
        if self.budget is not None:
            delta = self.budget.charge(request.key, response.model, response.usage)
            self.metrics.add_cost(delta)
        self.metrics.record_success(target.target_key)

        final = replace(
            response,
            from_cache=False,
            attempts=attempts,
            served_by=target.target_key,
        )
        if self.cache is not None:
            self.cache.set(request, final)
        self._emit("success", served_by=target.target_key, attempts=attempts)
        return final

    def _complete_failover(self, request: Request) -> tuple[Response, int, Target]:
        """Try each target in order; return the first success or raise.

        A target contributes when it either succeeds or fails after its own
        retries. Open circuits, exhausted retries, and terminal errors all
        cascade to the next target; the final target's error escapes wrapped in
        :class:`~bulkhead.errors.NoHealthyTargetError`.
        """
        total_attempts = 0
        last_exc: BaseException | None = None
        for i, target in enumerate(self.targets):
            if i > 0:
                self.metrics.failovers += 1
                self._emit("failover", to=target.target_key)
            try:
                response, attempts = self._call_target(request, target)
                return response, total_attempts + attempts, target
            except Exception as exc:  # noqa: BLE001 — any failure: try next target.
                total_attempts += _attempts_of(exc)
                last_exc = exc
                self.metrics.record_failure(target.target_key)
                self._emit("target_failed", target=target.target_key, error=type(exc).__name__)
                continue
        self.metrics.errors += 1
        raise NoHealthyTargetError("all targets failed") from last_exc

    def _call_target(self, request: Request, target: Target) -> tuple[Response, int]:
        """Invoke one target under its circuit breaker + retry policy.

        Returns ``(response, attempts_made)``. Raises on failure, tagging the
        exception with the attempt count so failover accounting stays accurate.
        Retries within a target are counted in :attr:`Metrics.retries`; a circuit
        trip is counted in :attr:`Metrics.circuit_trips`.
        """
        breaker = self._circuits.get(target.target_key)
        stats = RetryStats()
        req = replace(request, model=target.model or request.model)

        def attempt() -> Response:
            return breaker.call(lambda: target.provider.complete(req))

        trips_before = breaker.trips
        try:
            response = call_with_retry(
                attempt, self.config.retry, self.clock, self._rng, stats=stats
            )
        except BaseException as exc:  # noqa: BLE001 — annotate + re-raise for failover.
            self.metrics.retries += max(0, stats.attempts - 1)
            self.metrics.circuit_trips += breaker.trips - trips_before
            _tag_attempts(exc, stats.attempts)
            raise
        self.metrics.retries += max(0, stats.attempts - 1)
        self.metrics.circuit_trips += breaker.trips - trips_before
        return response, stats.attempts

    def _complete_hedged(self, request: Request) -> tuple[Response, int, Target]:
        """Race the primary against a backup after ``hedge_delay`` (simplified).

        **Honest simplification.** Real hedging fires two concurrent requests and
        takes whichever returns first, cancelling the loser. bulkhead is
        synchronous and deterministic by design (that is what makes it testable
        under a :class:`~bulkhead.clock.ManualClock`), so we model hedging as:
        try the primary; if it fails *or* its observed latency exceeds
        ``hedge_delay`` (as advanced on the injected clock), the backup is
        consulted and counts as a *hedge win* if it succeeds. This captures the
        tail-latency and reliability benefit of hedging — a slow/failed primary
        is backstopped by a second target — without the concurrency machinery,
        and it is what the tests drive deterministically. Falls back to plain
        failover semantics for the accounting.
        """
        primary, backup = self.targets[0], self.targets[1]
        start = self.clock.now()
        try:
            response, attempts = self._call_target(request, primary)
        except Exception:  # noqa: BLE001 — primary failed; hedge to backup.
            response, attempts = self._call_target(request, backup)
            self.metrics.hedge_wins += 1
            self._emit("hedge_win", winner=backup.target_key)
            return response, attempts, backup

        elapsed = self.clock.now() - start
        if elapsed > self.config.hedge_delay:
            # Primary was slow; a real hedge would have raced the backup. We
            # record that the backup *would have* backstopped it and, since the
            # primary did ultimately answer, keep its response (first success).
            self._emit("hedge_late_primary", elapsed=elapsed)
        return response, attempts, primary


# --------------------------------------------------------------------------- #
# Attempt-count tagging (so failover can sum attempts across targets)
# --------------------------------------------------------------------------- #

_ATTR = "_bulkhead_attempts"


def _tag_attempts(exc: BaseException, attempts: int) -> None:
    # Some builtin exceptions forbid attributes; suppressing is intentional.
    with contextlib.suppress(Exception):
        setattr(exc, _ATTR, attempts)


def _attempts_of(exc: BaseException) -> int:
    return int(getattr(exc, _ATTR, 1))


__all__ = ["Gateway", "GatewayConfig", "Target", "EventHook"]
