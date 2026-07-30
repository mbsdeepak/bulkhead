"""The exception taxonomy the whole gateway reasons about.

Reliability decisions hinge on *why* a call failed, so failures are modelled as
a small tree rather than bare strings. The retry policy and circuit breaker
never inspect vendor SDK exception classes directly — the provider layer maps
those onto this taxonomy (see :meth:`bulkhead.provider.AnthropicProvider`), and
everything above the provider seam branches only on these types.

The load-bearing distinction is :class:`TransientError` (worth retrying / a
signal to trip a circuit) versus :class:`TerminalError` (a bad request that
retrying will never fix). :func:`is_retryable` is the single predicate the retry
policy and router consult.
"""

from __future__ import annotations


class BulkheadError(Exception):
    """Base class for every error bulkhead raises or maps."""


# --------------------------------------------------------------------------- #
# Provider-originated errors (mapped from the vendor SDK)
# --------------------------------------------------------------------------- #


class ProviderError(BulkheadError):
    """A failure that originated at the model backend."""


class TransientError(ProviderError):
    """A retryable backend failure (5xx, connection reset, timeout-ish).

    Retrying a transient error on the same or a different target may succeed.
    Transient failures are what advance a circuit breaker toward OPEN.
    """


class TerminalError(ProviderError):
    """A non-retryable backend failure (4xx: bad request, auth, not found).

    Retrying is pointless — the request itself is wrong. The router treats a
    terminal error as an immediate failover trigger *without* consuming retry
    attempts, and it never trips a circuit (the backend is healthy; the caller
    is at fault).
    """


class RateLimitedError(TransientError):
    """The backend returned HTTP 429.

    Retryable, but politely: if the response carried a ``Retry-After`` the
    provider layer captures it in :attr:`retry_after` (seconds) so the retry
    policy can honor the server's requested delay instead of its own backoff.
    """

    def __init__(self, message: str = "rate limited by provider", *, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.retry_after = retry_after


class OverloadedError(TransientError):
    """The backend signalled overload (HTTP 529 / ``overloaded_error``).

    Retryable, and a strong signal to back off and consider failing over to a
    different target.
    """


class ProviderTimeoutError(TransientError):
    """The request to the backend timed out.

    Modelled as transient: a timeout is inconclusive, so a retry (ideally on a
    fresh target) is reasonable.
    """


# --------------------------------------------------------------------------- #
# Gateway-originated errors (raised by bulkhead's own machinery)
# --------------------------------------------------------------------------- #


class BudgetExceededError(BulkheadError):
    """A call was refused because it would exceed a per-key spend cap.

    Raised by :class:`bulkhead.budget.Budget` on the precheck, before any
    provider call is made — the gateway never spends money it has decided not
    to. Not retryable.
    """


class RateLimitExceededError(BulkheadError):
    """A call was refused because the per-key rate limit had no capacity.

    Raised by :class:`bulkhead.ratelimit.RateLimiter` in *raise* mode (in
    *block* mode the limiter sleeps instead). Not a provider error — the
    backend was never contacted.
    """


class CircuitOpenError(BulkheadError):
    """A call was short-circuited because the target's breaker is OPEN.

    Raised by :class:`bulkhead.circuit.CircuitBreaker`. This is the fast-fail
    that protects a struggling backend from more load; the router treats it as a
    failover trigger.
    """


class NoHealthyTargetError(BulkheadError):
    """Every target failed — the router exhausted its failover list.

    Carries the last underlying error as ``__cause__`` so the caller can see the
    final reason the gateway gave up.
    """


def is_retryable(exc: BaseException) -> bool:
    """Whether ``exc`` represents a failure worth retrying.

    ``True`` for transient provider failures (5xx, 429, overload, timeout);
    ``False`` for terminal provider failures (4xx) and for gateway-originated
    control errors like budget/rate-limit/circuit, which retrying would not
    help. This is the single predicate the retry policy consults.
    """
    return isinstance(exc, TransientError)
