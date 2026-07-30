"""Metrics: counters, snapshot immutability, hit rate, renderers."""

from __future__ import annotations

from bulkhead.metrics import Metrics, Snapshot


def test_counters_and_snapshot() -> None:
    m = Metrics()
    m.requests = 5
    m.retries = 2
    m.cache_hits = 3
    m.cache_misses = 1
    m.record_success("t1")
    m.record_success("t1")
    m.record_failure("t2")
    m.add_cost(0.25)
    snap = m.snapshot()
    assert isinstance(snap, Snapshot)
    assert snap.requests == 5
    assert snap.retries == 2
    assert snap.success_by_target == {"t1": 2}
    assert snap.failure_by_target == {"t2": 1}
    assert snap.total_cost_usd == 0.25


def test_cache_hit_rate() -> None:
    m = Metrics()
    m.cache_hits = 3
    m.cache_misses = 1
    assert m.snapshot().cache_hit_rate == 0.75


def test_cache_hit_rate_zero_when_no_lookups() -> None:
    assert Metrics().snapshot().cache_hit_rate == 0.0


def test_snapshot_is_isolated_from_later_mutation() -> None:
    m = Metrics()
    m.requests = 1
    snap = m.snapshot()
    m.requests = 99
    assert snap.requests == 1  # snapshot is a frozen copy


def test_to_dict_and_markdown() -> None:
    m = Metrics()
    m.requests = 2
    m.cache_hits = 1
    m.cache_misses = 1
    m.record_success("primary")
    d = m.snapshot().to_dict()
    assert d["requests"] == 2
    assert d["cache_hit_rate"] == 0.5
    md = m.snapshot().to_markdown()
    assert "| Requests | 2 |" in md
    assert "`primary`" in md
