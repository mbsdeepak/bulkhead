"""Provider abstraction: the only module that imports the ``anthropic`` SDK.

The gateway is provider-agnostic. It calls :meth:`Provider.complete` with a
normalized :class:`~bulkhead.types.Request` and receives a normalized
:class:`~bulkhead.types.Response`. Everything SDK-specific — client construction,
model-id prefixing, request-surface discipline, wire-format translation, and the
mapping of vendor exceptions onto :mod:`bulkhead.errors` — is isolated here.

The import of ``anthropic`` is *lazy* (inside ``_get_client`` and the exception
mapper), so importing this module — and running the entire test suite — requires
no ``anthropic`` install and no credentials. :class:`FakeProvider` is a fully
hermetic, programmable provider that drives every reliability path offline.

Opus 4.8 request discipline
---------------------------
We send only ``model``, ``max_tokens``, ``system``, ``messages``, and ``tools``.
``temperature`` / ``top_p`` / ``top_k`` are rejected by this model and are never
sent; adaptive thinking is opt-in and off by default.
"""

from __future__ import annotations

import os
from typing import Any, Protocol, runtime_checkable

from .clock import Clock
from .errors import (
    OverloadedError,
    ProviderTimeoutError,
    RateLimitedError,
    TerminalError,
    TransientError,
)
from .types import ProviderName, Request, Response, ToolCall, Usage

# Provider defaults. Bedrock ids carry the ``anthropic.`` prefix; the direct API
# uses the bare id. Only client construction and the id prefix differ — the
# ``.messages.create(...)`` surface is identical across the two.
DEFAULT_MODEL = "claude-opus-4-8"
DEFAULT_MAX_TOKENS = 1024


@runtime_checkable
class Provider(Protocol):
    """A source of completions.

    Implementations turn one :class:`Request` into one :class:`Response`.
    :class:`AnthropicProvider` talks to the real API (Bedrock or direct);
    :class:`FakeProvider` scripts behavior for hermetic tests and the demo.
    """

    name: str

    def complete(self, request: Request) -> Response:
        """Produce a single completion for ``request``."""
        ...


# --------------------------------------------------------------------------- #
# Anthropic provider (Bedrock default / direct)
# --------------------------------------------------------------------------- #


class AnthropicProvider:
    """Claude via the official ``anthropic`` SDK (Bedrock or direct API).

    Configuration is entirely by environment so the same code runs in either
    mode:

    - ``BULKHEAD_PROVIDER`` — ``bedrock`` (default) or ``anthropic``.
    - ``BULKHEAD_MODEL``    — override the default model id.
    - ``AWS_REGION``        — Bedrock region (default ``us-east-1``).

    The SDK import and client construction are deferred to first use, so
    importing this module never requires ``anthropic`` or credentials. Vendor
    exceptions are translated into the :mod:`bulkhead.errors` taxonomy so the
    retry policy and circuit breaker can reason about failures without ever
    importing the SDK.
    """

    name = ProviderName.ANTHROPIC.value

    def __init__(
        self,
        client: Any | None = None,
        *,
        model: str | None = None,
        provider: str | None = None,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        thinking: bool = False,
    ) -> None:
        self.provider = provider or os.environ.get("BULKHEAD_PROVIDER", "bedrock")
        self.max_tokens = max_tokens
        self.thinking = thinking
        base_model = model or os.environ.get("BULKHEAD_MODEL") or DEFAULT_MODEL
        self.model = self._resolve_model(self.provider, base_model)
        self._client = client

    @staticmethod
    def _resolve_model(provider: str, base_model: str) -> str:
        """Apply the Bedrock ``anthropic.`` prefix convention.

        Bedrock ids carry the prefix; direct-API ids do not. This mirrors the
        prefix handling in the sibling ``gauntlet`` repo so a bare id resolves
        correctly under either provider.
        """
        if provider == "bedrock" and not base_model.startswith("anthropic."):
            return f"anthropic.{base_model}"
        if provider == "anthropic" and base_model.startswith("anthropic."):
            return base_model[len("anthropic.") :]
        return base_model

    def _get_client(self) -> Any:
        """Construct (once, lazily) the SDK client for this provider."""
        if self._client is not None:
            return self._client
        if self.provider == "bedrock":
            from anthropic import AnthropicBedrock

            self._client = AnthropicBedrock(aws_region=os.environ.get("AWS_REGION", "us-east-1"))
        else:
            from anthropic import Anthropic

            self._client = Anthropic()
        return self._client

    def complete(self, request: Request) -> Response:
        client = self._get_client()
        # Minimal request surface — see module docstring. No sampling params.
        params: dict[str, Any] = {
            "model": request.model or self.model,
            "max_tokens": request.max_tokens or self.max_tokens,
            "messages": [dict(m) for m in request.messages],
        }
        if request.system:
            params["system"] = request.system
        if request.tools:
            params["tools"] = [dict(t) for t in request.tools]
        if self.thinking:
            params["thinking"] = {"type": "adaptive"}

        try:
            response = client.messages.create(**params)
        except Exception as exc:  # noqa: BLE001 — deliberately map *everything*.
            raise _map_exception(exc) from exc
        return self._normalize(response, params["model"])

    def _normalize(self, response: Any, model: str) -> Response:
        """Fold an SDK response object into a :class:`Response`."""
        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        for block in getattr(response, "content", []) or []:
            btype = getattr(block, "type", None)
            if btype == "text":
                text_parts.append(block.text)
            elif btype == "tool_use":
                tool_calls.append(
                    ToolCall(id=block.id, name=block.name, input=dict(block.input))
                )
        raw_usage = getattr(response, "usage", None)
        usage = Usage(
            input_tokens=getattr(raw_usage, "input_tokens", 0) or 0,
            output_tokens=getattr(raw_usage, "output_tokens", 0) or 0,
        )
        return Response(
            text="".join(text_parts),
            model=model,
            provider=self.name,
            stop_reason=getattr(response, "stop_reason", "end_turn") or "end_turn",
            usage=usage,
            tool_calls=tuple(tool_calls),
            served_by=self.name,
        )


def _retry_after_from(exc: Any) -> float | None:
    """Best-effort extraction of a ``Retry-After`` header (seconds).

    Done defensively with ``getattr``/duck typing because ``anthropic`` may not
    be installed and the SDK's exception shape varies across versions. Returns
    ``None`` if no usable value is present.
    """
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if headers is None:
        return None
    try:
        value = headers.get("retry-after")
    except Exception:  # noqa: BLE001 — headers may be a plain dict or absent.
        value = None
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _map_exception(exc: Exception) -> Exception:
    """Map an ``anthropic`` SDK exception onto the bulkhead taxonomy.

    The mapping is *defensive*: it inspects ``status_code`` and class names via
    ``getattr`` rather than ``isinstance`` against SDK classes, so it works even
    when ``anthropic`` is not importable (the classes simply won't match, and we
    fall through to the status-code / name heuristics). Rules:

    - 429                → :class:`RateLimitedError` (with ``retry_after``)
    - 529 / "overloaded" → :class:`OverloadedError`
    - timeout / connect  → :class:`ProviderTimeoutError`
    - other 5xx          → :class:`TransientError`
    - 4xx                → :class:`TerminalError`
    - anything else      → :class:`TransientError` (fail safe: retry the unknown)
    """
    name = type(exc).__name__.lower()
    status = getattr(exc, "status_code", None)

    if status == 429 or "ratelimit" in name:
        return RateLimitedError(str(exc) or "rate limited", retry_after=_retry_after_from(exc))
    if status == 529 or "overloaded" in name:
        return OverloadedError(str(exc) or "overloaded")
    if "timeout" in name or "timedout" in name or "connect" in name:
        return ProviderTimeoutError(str(exc) or "provider timeout")
    if isinstance(status, int):
        if 500 <= status < 600:
            return TransientError(str(exc) or f"provider {status}")
        if 400 <= status < 500:
            return TerminalError(str(exc) or f"provider {status}")
    # Unknown/unclassifiable: treat as transient so a retry gets a chance.
    return TransientError(str(exc) or "unknown provider error")


# --------------------------------------------------------------------------- #
# Fake provider (hermetic tests / offline demo)
# --------------------------------------------------------------------------- #


class FakeProvider:
    """A programmable, offline :class:`Provider` for tests and the demo.

    Constructed with a *script*: an ordered list of behaviors, one consumed per
    call. Each behavior is one of

    - a :class:`~bulkhead.types.Response` — returned verbatim;
    - an ``Exception`` instance — raised (drives retry / circuit / failover);
    - a ``float`` — a delay in seconds consumed via the injected :class:`Clock`
      before returning a default OK response (drives timeout/hedging tests);
    - a ``(delay, behavior)`` tuple — sleep ``delay`` then apply ``behavior``.

    When the script is exhausted it repeats the *last* behavior, so a test can
    say "fail twice then succeed forever" with a 3-element script.
    :attr:`calls` records how many times :meth:`complete` ran, which is what
    makes "the cache short-circuited the provider" and "retry stopped after N
    attempts" checkable.
    """

    def __init__(
        self,
        script: list[Any] | None = None,
        *,
        name: str = ProviderName.FAKE.value,
        clock: Clock | None = None,
        default_text: str = "ok",
    ) -> None:
        self.name = name
        self._script = list(script or [])
        self._clock = clock
        self._default_text = default_text
        self.calls = 0

    def _default_response(self) -> Response:
        return Response(
            text=self._default_text,
            model=self.name,
            provider=self.name,
            stop_reason="end_turn",
            usage=Usage(input_tokens=10, output_tokens=5),
            served_by=self.name,
        )

    def complete(self, request: Request) -> Response:
        self.calls += 1
        behavior = self._next_behavior()

        delay = 0.0
        if isinstance(behavior, tuple):
            delay, behavior = behavior
        elif isinstance(behavior, (int, float)) and not isinstance(behavior, bool):
            delay, behavior = float(behavior), None

        if delay and self._clock is not None:
            self._clock.sleep(delay)

        if isinstance(behavior, Exception):
            raise behavior
        if isinstance(behavior, Response):
            return behavior
        return self._default_response()

    def _next_behavior(self) -> Any:
        if not self._script:
            return None
        if self.calls <= len(self._script):
            return self._script[self.calls - 1]
        return self._script[-1]  # repeat the last behavior once exhausted


__all__ = [
    "Provider",
    "AnthropicProvider",
    "FakeProvider",
    "DEFAULT_MODEL",
    "DEFAULT_MAX_TOKENS",
]
