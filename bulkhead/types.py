"""Normalized data types spoken by the gateway.

These frozen dataclasses are the *lingua franca* of the gateway. A caller builds
a :class:`Request`; the provider layer translates it to and from the vendor SDK
shapes and hands back a :class:`Response`. Every intermediate stage — retry,
circuit breaker, rate limiter, cache, budget, router — reads and writes only
these types, never an SDK object. That is what keeps the whole pipeline testable
offline and providers swappable.

A :class:`Request` also carries the identity fields the reliability machinery
keys on: ``key`` (a tenant / API-key / caller id) is the unit that budgets and
rate limits are enforced *per*. Two requests with the same semantic content but
different keys are billed and throttled independently.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


class ProviderName(StrEnum):
    """The backends a target may resolve to.

    ``ANTHROPIC`` covers both Bedrock and the direct API — from the gateway's
    point of view they are the same normalized provider (see
    :mod:`bulkhead.provider`). ``FAKE`` is the hermetic test/demo provider.
    """

    ANTHROPIC = "anthropic"
    FAKE = "fake"


class Outcome(StrEnum):
    """How a single gateway ``complete`` resolved, for metrics and events."""

    SUCCESS = "success"
    CACHED = "cached"
    FAILED_OVER = "failed_over"
    RATE_LIMITED = "rate_limited"
    BUDGET_EXCEEDED = "budget_exceeded"
    ERROR = "error"


@dataclass(frozen=True)
class Usage:
    """Token accounting for a single provider call.

    Kept provider-agnostic so :mod:`bulkhead.budget` never imports the SDK. The
    ``__add__`` overload lets a :class:`~bulkhead.budget.CostMeter` accumulate
    usage across many calls with plain ``sum``-style folding.
    """

    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def __add__(self, other: Usage) -> Usage:
        return Usage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
        )


@dataclass(frozen=True)
class ToolCall:
    """A request from the model to invoke a tool.

    ``id`` is the provider-assigned ``tool_use`` id; ``input`` is the parsed
    JSON arguments. The gateway does not execute tools — it carries tool calls
    through so a caller's agent loop can — but their *presence* matters: a
    response with tool calls is never cached (see :mod:`bulkhead.cache`).
    """

    id: str
    name: str
    input: dict[str, Any]


@dataclass(frozen=True)
class Request:
    """A normalized completion request.

    ``model`` here is the caller's *preferred* model; the router may override it
    per :class:`~bulkhead.router.Target` during failover, so it is advisory. The
    semantically-relevant fields for caching are ``model``, ``system``,
    ``messages``, ``tools``, and ``max_tokens`` — ``key``, ``tenant``, and
    ``metadata`` are routing/observability context and never affect the cache
    key.

    ``key`` is the throttling/budget principal (an API key, tenant, or user id).
    ``tenant`` is an optional coarser grouping for reporting. ``metadata`` is an
    opaque bag echoed into events for tracing.
    """

    messages: tuple[dict[str, Any], ...]
    model: str = ""
    max_tokens: int = 1024
    system: str | None = None
    tools: tuple[dict[str, Any], ...] = ()
    key: str = "default"
    tenant: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Response:
    """A normalized completion response with observability fields.

    Beyond the model output (``text``, ``tool_calls``, ``usage``,
    ``stop_reason``) this carries the gateway's own accounting so a caller can
    see *how* the answer was produced without parsing logs:

    - ``from_cache`` — the answer was served from the cache; no provider call.
    - ``attempts`` — total provider attempts across retries and failover.
    - ``served_by`` — the target/provider name that actually produced it, or
      ``"cache"`` on a cache hit.
    """

    text: str
    model: str
    provider: str
    stop_reason: str
    usage: Usage
    tool_calls: tuple[ToolCall, ...] = ()
    from_cache: bool = False
    attempts: int = 1
    served_by: str = ""

    @property
    def has_tool_calls(self) -> bool:
        return bool(self.tool_calls)
