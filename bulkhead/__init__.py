"""bulkhead — a resilient LLM gateway in ~2k readable lines of Python.

Retries, circuit breaking, rate limiting, caching, failover, and cost governance
in front of any provider. Turns a flaky, rate-limited, expensive model backend
into a dependable one. The signature design choice — a deterministic injected
:class:`Clock` — makes every timing decision (backoff, recovery windows,
rate-limit refill, hedging) provably unit-testable with zero real sleeping and
zero network.

Public API::

    from bulkhead import Gateway, Target, Request, AnthropicProvider
"""

from __future__ import annotations

from .budget import Budget, CostMeter, Price, price_for, usd_cost
from .cache import ExactCache, HashingEmbedder, SemanticCache
from .circuit import CircuitBreaker, CircuitConfig, CircuitState
from .clock import Clock, ManualClock, SystemClock
from .errors import (
    BudgetExceededError,
    BulkheadError,
    CircuitOpenError,
    NoHealthyTargetError,
    OverloadedError,
    ProviderError,
    ProviderTimeoutError,
    RateLimitedError,
    RateLimitExceededError,
    TerminalError,
    TransientError,
    is_retryable,
)
from .metrics import Metrics, Snapshot
from .provider import AnthropicProvider, FakeProvider, Provider
from .ratelimit import Mode, RateLimiter, TokenBucket
from .retry import RetryPolicy, call_with_retry
from .router import Gateway, GatewayConfig, Target
from .types import Outcome, ProviderName, Request, Response, ToolCall, Usage

__version__ = "0.1.0"

__all__ = [
    # Core pipeline
    "Gateway",
    "GatewayConfig",
    "Target",
    # Types
    "Request",
    "Response",
    "Usage",
    "ToolCall",
    "ProviderName",
    "Outcome",
    # Providers
    "Provider",
    "AnthropicProvider",
    "FakeProvider",
    # Clock
    "Clock",
    "SystemClock",
    "ManualClock",
    # Reliability primitives
    "RetryPolicy",
    "call_with_retry",
    "CircuitBreaker",
    "CircuitConfig",
    "CircuitState",
    "RateLimiter",
    "TokenBucket",
    "Mode",
    "ExactCache",
    "SemanticCache",
    "HashingEmbedder",
    # Cost governance
    "Budget",
    "CostMeter",
    "Price",
    "price_for",
    "usd_cost",
    # Metrics
    "Metrics",
    "Snapshot",
    # Errors
    "BulkheadError",
    "ProviderError",
    "TransientError",
    "TerminalError",
    "RateLimitedError",
    "OverloadedError",
    "ProviderTimeoutError",
    "BudgetExceededError",
    "RateLimitExceededError",
    "CircuitOpenError",
    "NoHealthyTargetError",
    "is_retryable",
    "__version__",
]
