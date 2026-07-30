"""Caching: exact hit/miss, TTL, no-cache rules, semantic similarity."""

from __future__ import annotations

from bulkhead.cache import (
    ExactCache,
    HashingEmbedder,
    SemanticCache,
    is_cacheable,
    request_fingerprint,
)
from bulkhead.clock import ManualClock
from bulkhead.types import Request, Response, ToolCall, Usage


def _req(text: str, *, key: str = "k", model: str = "claude-opus-4-8") -> Request:
    return Request(messages=({"role": "user", "content": text},), model=model, key=key)


def _resp(text: str = "hi", *, tool_calls=()) -> Response:
    return Response(
        text=text,
        model="claude-opus-4-8",
        provider="fake",
        stop_reason="end_turn",
        usage=Usage(1, 1),
        tool_calls=tuple(tool_calls),
    )


def test_fingerprint_ignores_key_and_metadata() -> None:
    a = Request(messages=({"role": "user", "content": "q"},), model="m", key="tenant-a")
    b = Request(
        messages=({"role": "user", "content": "q"},),
        model="m",
        key="tenant-b",
        metadata={"trace": "x"},
    )
    assert request_fingerprint(a) == request_fingerprint(b)


def test_fingerprint_differs_on_content() -> None:
    assert request_fingerprint(_req("a")) != request_fingerprint(_req("b"))
    assert request_fingerprint(_req("a", model="m1")) != request_fingerprint(
        _req("a", model="m2")
    )


def test_exact_cache_hit_and_miss() -> None:
    clock = ManualClock()
    cache = ExactCache(clock, ttl=100)
    assert cache.get(_req("q")) is None  # miss
    cache.set(_req("q"), _resp("answer"))
    hit = cache.get(_req("q"))
    assert hit is not None
    assert hit.text == "answer"
    assert hit.from_cache is True
    assert hit.served_by == "cache"


def test_exact_cache_ttl_expiry_via_clock() -> None:
    clock = ManualClock()
    cache = ExactCache(clock, ttl=30)
    cache.set(_req("q"), _resp("answer"))
    clock.advance(29)
    assert cache.get(_req("q")) is not None
    clock.advance(1)  # now at ttl boundary => expired
    assert cache.get(_req("q")) is None
    assert len(cache) == 0  # dropped lazily


def test_tool_use_response_not_cached() -> None:
    clock = ManualClock()
    cache = ExactCache(clock)
    tc = ToolCall(id="t1", name="search", input={})
    resp = _resp("acting", tool_calls=[tc])
    assert is_cacheable(resp) is False
    cache.set(_req("q"), resp)
    assert cache.get(_req("q")) is None
    assert len(cache) == 0


def test_clean_text_response_is_cacheable() -> None:
    assert is_cacheable(_resp("clean")) is True


def test_hashing_embedder_is_deterministic_and_normalized() -> None:
    emb = HashingEmbedder(dim=64)
    v1 = emb.embed("the quick brown fox")
    v2 = emb.embed("the quick brown fox")
    assert v1 == v2
    norm = sum(x * x for x in v1) ** 0.5
    assert abs(norm - 1.0) < 1e-9


def test_hashing_embedder_empty_text_is_zero_vector() -> None:
    v = HashingEmbedder(dim=16).embed("")
    assert v == [0.0] * 16


def test_semantic_cache_hit_above_threshold() -> None:
    clock = ManualClock()
    cache = SemanticCache(clock, threshold=0.9, ttl=100)
    cache.set(_req("how do I reset my password"), _resp("click reset"))
    # Identical text => cosine 1.0 => hit.
    hit = cache.get(_req("how do I reset my password"))
    assert hit is not None
    assert hit.text == "click reset"
    assert hit.from_cache is True


def test_semantic_cache_miss_below_threshold() -> None:
    clock = ManualClock()
    cache = SemanticCache(clock, threshold=0.99, ttl=100)
    cache.set(_req("how do I reset my password"), _resp("click reset"))
    miss = cache.get(_req("what is the capital of France"))
    assert miss is None


def test_semantic_cache_respects_ttl() -> None:
    clock = ManualClock()
    cache = SemanticCache(clock, threshold=0.5, ttl=10)
    cache.set(_req("hello world"), _resp("hi"))
    clock.advance(11)
    assert cache.get(_req("hello world")) is None
    assert len(cache) == 0


def test_semantic_cache_never_stores_tool_use() -> None:
    clock = ManualClock()
    cache = SemanticCache(clock)
    cache.set(_req("q"), _resp("x", tool_calls=[ToolCall("t", "n", {})]))
    assert len(cache) == 0
