"""Provider layer: FakeProvider scripting, normalization, SDK-exception mapping.

None of these tests import ``anthropic``. Normalization is checked against a
duck-typed fake response object, and the exception mapper is exercised with
plain exceptions carrying ``status_code``/``response`` attributes shaped like the
SDK's — so the taxonomy mapping is verified without the SDK present.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from bulkhead.errors import (
    OverloadedError,
    ProviderTimeoutError,
    RateLimitedError,
    TerminalError,
    TransientError,
)
from bulkhead.provider import AnthropicProvider, FakeProvider, _map_exception
from bulkhead.types import Request, Response, Usage


def _req(text: str = "hi") -> Request:
    return Request(messages=({"role": "user", "content": text},), model="claude-opus-4-8")


# -- FakeProvider ----------------------------------------------------------- #


def test_fake_provider_returns_default_and_counts_calls() -> None:
    p = FakeProvider()
    r = p.complete(_req())
    assert isinstance(r, Response)
    assert r.text == "ok"
    assert p.calls == 1


def test_fake_provider_scripts_responses_and_exceptions() -> None:
    canned = Response("scripted", "m", "fake", "end_turn", Usage(1, 1))
    p = FakeProvider(script=[TransientError("boom"), canned])
    with pytest.raises(TransientError):
        p.complete(_req())
    assert p.complete(_req()).text == "scripted"
    assert p.calls == 2


def test_fake_provider_repeats_last_behavior_when_exhausted() -> None:
    p = FakeProvider(script=[TransientError("down")])
    for _ in range(3):
        with pytest.raises(TransientError):
            p.complete(_req())
    assert p.calls == 3


def test_fake_provider_consumes_delay_via_clock() -> None:
    from bulkhead.clock import ManualClock

    clock = ManualClock()
    p = FakeProvider(script=[2.5], clock=clock)  # bare float => delay then OK
    r = p.complete(_req())
    assert r.text == "ok"
    assert clock.now() == 2.5


def test_fake_provider_tuple_delay_then_exception() -> None:
    from bulkhead.clock import ManualClock

    clock = ManualClock()
    p = FakeProvider(script=[(1.0, TransientError("slow-fail"))], clock=clock)
    with pytest.raises(TransientError):
        p.complete(_req())
    assert clock.now() == 1.0


# -- AnthropicProvider model resolution + normalization --------------------- #


def test_bedrock_prefixes_model() -> None:
    p = AnthropicProvider(client=object(), provider="bedrock")
    assert p.model == "anthropic.claude-opus-4-8"


def test_anthropic_strips_prefix() -> None:
    p = AnthropicProvider(client=object(), provider="anthropic", model="anthropic.claude-opus-4-8")
    assert p.model == "claude-opus-4-8"


class _FakeClient:
    """Mimics ``client.messages.create`` and captures params."""

    def __init__(self, response) -> None:
        self._response = response
        self.captured = None
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **params):
        self.captured = params
        return self._response


def _sdk_response(content, stop_reason="end_turn", usage=None):
    return SimpleNamespace(
        content=content,
        stop_reason=stop_reason,
        usage=usage or SimpleNamespace(input_tokens=100, output_tokens=20),
    )


def test_normalize_text_response() -> None:
    resp = _sdk_response([SimpleNamespace(type="text", text="hello")])
    p = AnthropicProvider(client=_FakeClient(resp), provider="anthropic")
    out = p.complete(_req())
    assert out.text == "hello"
    assert out.usage == Usage(100, 20)
    assert out.provider == "anthropic"


def test_normalize_tool_use_response() -> None:
    resp = _sdk_response(
        [
            SimpleNamespace(type="text", text="checking"),
            SimpleNamespace(type="tool_use", id="tu1", name="search", input={"q": "x"}),
        ],
        stop_reason="tool_use",
    )
    p = AnthropicProvider(client=_FakeClient(resp), provider="anthropic")
    out = p.complete(_req())
    assert out.has_tool_calls
    assert out.tool_calls[0].name == "search"
    assert out.stop_reason == "tool_use"


def test_minimal_request_surface_no_sampling_params() -> None:
    client = _FakeClient(_sdk_response([SimpleNamespace(type="text", text="ok")]))
    p = AnthropicProvider(client=client, provider="anthropic")
    p.complete(Request(messages=({"role": "user", "content": "hi"},), system="sys", max_tokens=64))
    params = client.captured
    assert params["system"] == "sys"
    assert params["max_tokens"] == 64
    assert "temperature" not in params
    assert "top_p" not in params
    assert "top_k" not in params
    assert "thinking" not in params


def test_thinking_opt_in() -> None:
    client = _FakeClient(_sdk_response([SimpleNamespace(type="text", text="ok")]))
    p = AnthropicProvider(client=client, provider="anthropic", thinking=True)
    p.complete(_req())
    assert client.captured["thinking"] == {"type": "adaptive"}


def test_sdk_exception_is_mapped_on_complete() -> None:
    class _BoomClient:
        def __init__(self):
            self.messages = SimpleNamespace(create=self._create)

        def _create(self, **_):
            raise SimpleRateLimit()

    class SimpleRateLimit(Exception):
        status_code = 429
        response = SimpleNamespace(headers={"retry-after": "4"})

    p = AnthropicProvider(client=_BoomClient(), provider="anthropic")
    with pytest.raises(RateLimitedError) as ei:
        p.complete(_req())
    assert ei.value.retry_after == 4.0


# -- Exception mapping (no SDK import) -------------------------------------- #


def _exc(status=None, name="APIError", headers=None):
    cls = type(name, (Exception,), {})
    e = cls("boom")
    if status is not None:
        e.status_code = status
    if headers is not None:
        e.response = SimpleNamespace(headers=headers)
    return e


def test_map_429_to_rate_limited_with_retry_after() -> None:
    mapped = _map_exception(_exc(429, headers={"retry-after": "7"}))
    assert isinstance(mapped, RateLimitedError)
    assert mapped.retry_after == 7.0


def test_map_529_to_overloaded() -> None:
    assert isinstance(_map_exception(_exc(529)), OverloadedError)


def test_map_overloaded_by_name() -> None:
    assert isinstance(_map_exception(_exc(None, name="OverloadedError")), OverloadedError)


def test_map_timeout_by_name() -> None:
    assert isinstance(_map_exception(_exc(None, name="APITimeoutError")), ProviderTimeoutError)


def test_map_5xx_to_transient() -> None:
    assert isinstance(_map_exception(_exc(503)), TransientError)


def test_map_4xx_to_terminal() -> None:
    assert isinstance(_map_exception(_exc(400)), TerminalError)
    assert isinstance(_map_exception(_exc(404)), TerminalError)


def test_map_unknown_to_transient_failsafe() -> None:
    assert isinstance(_map_exception(_exc(None)), TransientError)


def test_missing_retry_after_is_none() -> None:
    mapped = _map_exception(_exc(429))
    assert isinstance(mapped, RateLimitedError)
    assert mapped.retry_after is None
