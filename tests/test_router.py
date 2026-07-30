"""End-to-end Gateway pipeline: FakeProvider + ManualClock, fully offline.

Every path — retry-then-success, failover, cache short-circuit, budget block,
rate-limit, circuit-open failover, and the hedge model — is driven with virtual
time so nothing sleeps and nothing hits the network.
"""

from __future__ import annotations

import pytest

from bulkhead.budget import Budget
from bulkhead.cache import ExactCache
from bulkhead.circuit import CircuitConfig
from bulkhead.clock import ManualClock
from bulkhead.errors import (
    BudgetExceededError,
    NoHealthyTargetError,
    RateLimitExceededError,
    TerminalError,
    TransientError,
)
from bulkhead.provider import FakeProvider
from bulkhead.ratelimit import Mode, RateLimiter
from bulkhead.retry import RetryPolicy
from bulkhead.router import Gateway, GatewayConfig, Target
from bulkhead.types import Request, Response, ToolCall, Usage


def _req(text: str = "hi", *, key: str = "k", max_tokens: int = 32) -> Request:
    return Request(
        messages=({"role": "user", "content": text},),
        model="claude-opus-4-8",
        max_tokens=max_tokens,
        key=key,
    )


def _ok(text: str, provider: str = "fake") -> Response:
    return Response(text, "claude-opus-4-8", provider, "end_turn", Usage(10, 5), served_by=provider)


def _gw(targets, clock, **kw) -> Gateway:
    return Gateway(targets, clock=clock, **kw)


# -- retry then success ----------------------------------------------------- #


def test_retry_then_success_records_attempts() -> None:
    clock = ManualClock()
    p = FakeProvider(script=[TransientError("503"), TransientError("503"), _ok("done")], clock=clock)
    gw = _gw(
        [Target(p, model="claude-opus-4-8")],
        clock,
        config=GatewayConfig(retry=RetryPolicy(max_attempts=4)),
    )
    resp = gw.complete(_req())
    assert resp.text == "done"
    assert resp.attempts == 3
    assert resp.from_cache is False
    assert p.calls == 3
    assert gw.metrics.snapshot().retries == 2


# -- failover --------------------------------------------------------------- #


def test_failover_to_second_target() -> None:
    clock = ManualClock()
    down = FakeProvider(script=[TransientError("down")], name="primary", clock=clock)
    up = FakeProvider(script=[_ok("backup", "backup")], name="backup", clock=clock)
    gw = _gw(
        [Target(down, key="primary"), Target(up, key="backup")],
        clock,
        config=GatewayConfig(retry=RetryPolicy(max_attempts=2)),
    )
    resp = gw.complete(_req())
    assert resp.text == "backup"
    assert resp.served_by == "backup"
    snap = gw.metrics.snapshot()
    assert snap.failovers == 1
    assert snap.failure_by_target == {"primary": 1}
    assert snap.success_by_target == {"backup": 1}


def test_terminal_error_fails_over_without_wasting_retries() -> None:
    clock = ManualClock()
    bad = FakeProvider(script=[TerminalError("400")], name="primary", clock=clock)
    good = FakeProvider(script=[_ok("ok", "backup")], name="backup", clock=clock)
    gw = _gw(
        [Target(bad, key="primary"), Target(good, key="backup")],
        clock,
        config=GatewayConfig(retry=RetryPolicy(max_attempts=5)),
    )
    resp = gw.complete(_req())
    assert resp.served_by == "backup"
    assert bad.calls == 1  # terminal => not retried
    assert clock.slept == []  # no backoff for a terminal error


def test_all_targets_fail_raises_no_healthy_target() -> None:
    clock = ManualClock()
    a = FakeProvider(script=[TransientError("a")], name="a", clock=clock)
    b = FakeProvider(script=[TransientError("b")], name="b", clock=clock)
    gw = _gw(
        [Target(a, key="a"), Target(b, key="b")],
        clock,
        config=GatewayConfig(retry=RetryPolicy(max_attempts=1)),
    )
    with pytest.raises(NoHealthyTargetError):
        gw.complete(_req())
    assert gw.metrics.snapshot().errors == 1


# -- cache ------------------------------------------------------------------ #


def test_cache_short_circuits_provider() -> None:
    clock = ManualClock()
    p = FakeProvider(script=[_ok("first")], clock=clock)
    gw = _gw([Target(p, model="claude-opus-4-8")], clock, cache=ExactCache(clock, ttl=100))
    r1 = gw.complete(_req("same"))
    assert r1.from_cache is False
    r2 = gw.complete(_req("same"))
    assert r2.from_cache is True
    assert r2.served_by == "cache"
    assert p.calls == 1  # second request never touched the provider
    snap = gw.metrics.snapshot()
    assert snap.cache_hits == 1
    assert snap.cache_misses == 1


def test_tool_use_response_is_not_cached() -> None:
    clock = ManualClock()
    tool_resp = Response(
        "acting", "claude-opus-4-8", "fake", "tool_use", Usage(1, 1),
        tool_calls=(ToolCall("t", "search", {}),),
    )
    p = FakeProvider(script=[tool_resp, _ok("second")], clock=clock)
    gw = _gw([Target(p, model="claude-opus-4-8")], clock, cache=ExactCache(clock))
    r1 = gw.complete(_req("q"))
    assert r1.has_tool_calls
    r2 = gw.complete(_req("q"))  # not cached => provider called again
    assert r2.text == "second"
    assert p.calls == 2


# -- budget ----------------------------------------------------------------- #


def test_budget_blocks_before_provider_call() -> None:
    clock = ManualClock()
    p = FakeProvider(script=[_ok("should not run")], clock=clock)
    gw = _gw(
        [Target(p, model="claude-opus-4-8")],
        clock,
        budget=Budget(caps={"k": 0.0000001}),
    )
    with pytest.raises(BudgetExceededError):
        gw.complete(_req(max_tokens=100_000))
    assert p.calls == 0  # never spent


def test_budget_charges_after_success() -> None:
    clock = ManualClock()
    p = FakeProvider(script=[_ok("done")], clock=clock)
    budget = Budget(caps={"k": 100.0})
    gw = _gw([Target(p, model="claude-opus-4-8")], clock, budget=budget)
    gw.complete(_req())
    assert budget.meter.spent("k") > 0
    assert gw.metrics.snapshot().total_cost_usd > 0


# -- rate limit ------------------------------------------------------------- #


def test_rate_limit_raise_mode_blocks_third_call() -> None:
    clock = ManualClock()
    p = FakeProvider(clock=clock)
    rl = RateLimiter(clock, rpm=60, tpm=10**9, mode=Mode.RAISE, burst_rpm=2)
    gw = _gw([Target(p, model="claude-opus-4-8")], clock, rate_limiter=rl)
    gw.complete(_req())
    gw.complete(_req())
    with pytest.raises(RateLimitExceededError):
        gw.complete(_req())


def test_rate_limit_block_mode_sleeps_on_clock() -> None:
    clock = ManualClock()
    p = FakeProvider(clock=clock)
    rl = RateLimiter(clock, rpm=60, tpm=10**9, mode=Mode.BLOCK, burst_rpm=1)
    gw = _gw([Target(p, model="claude-opus-4-8")], clock, rate_limiter=rl)
    gw.complete(_req())
    gw.complete(_req())  # must wait ~1s of virtual time for refill
    assert clock.now() == pytest.approx(1.0)


# -- circuit + failover ----------------------------------------------------- #


def test_open_circuit_fails_over_to_backup() -> None:
    clock = ManualClock()
    down = FakeProvider(script=[TransientError("down")], name="primary", clock=clock)
    up = FakeProvider(script=[_ok("backup", "backup")], name="backup", clock=clock)
    gw = _gw(
        [Target(down, key="primary"), Target(up, key="backup")],
        clock,
        config=GatewayConfig(
            retry=RetryPolicy(max_attempts=2),
            circuit=CircuitConfig(failure_threshold=2, recovery_timeout=30),
        ),
    )
    # First request: primary fails twice (trips its breaker), fails over to backup.
    r1 = gw.complete(_req())
    assert r1.served_by == "backup"
    assert gw.metrics.snapshot().circuit_trips >= 1
    # Second request: primary circuit is OPEN -> immediate failover, primary untouched.
    calls_before = down.calls
    up2 = FakeProvider(script=[_ok("backup", "backup")], name="backup", clock=clock)
    gw.targets[1] = Target(up2, key="backup")
    r2 = gw.complete(_req("again"))
    assert r2.served_by == "backup"
    assert down.calls == calls_before  # open circuit short-circuited the primary


# -- hedge ------------------------------------------------------------------ #


def test_hedge_backs_up_a_failed_primary() -> None:
    clock = ManualClock()
    slow = FakeProvider(script=[TransientError("primary failed")], name="primary", clock=clock)
    backup = FakeProvider(script=[_ok("hedged", "backup")], name="backup", clock=clock)
    gw = _gw(
        [Target(slow, key="primary"), Target(backup, key="backup")],
        clock,
        config=GatewayConfig(
            hedge_enabled=True,
            hedge_delay=0.5,
            retry=RetryPolicy(max_attempts=1),
        ),
    )
    resp = gw.complete(_req())
    assert resp.text == "hedged"
    assert resp.served_by == "backup"
    assert gw.metrics.snapshot().hedge_wins == 1


def test_hedge_keeps_fast_primary() -> None:
    clock = ManualClock()
    fast = FakeProvider(script=[_ok("primary")], name="primary", clock=clock)
    backup = FakeProvider(script=[_ok("backup", "backup")], name="backup", clock=clock)
    gw = _gw(
        [Target(fast, key="primary"), Target(backup, key="backup")],
        clock,
        config=GatewayConfig(hedge_enabled=True, hedge_delay=0.5),
    )
    resp = gw.complete(_req())
    assert resp.served_by == "primary"
    assert backup.calls == 0
    assert gw.metrics.snapshot().hedge_wins == 0


# -- observability ---------------------------------------------------------- #


def test_event_hook_receives_structured_events() -> None:
    clock = ManualClock()
    events: list[tuple[str, dict]] = []
    p = FakeProvider(script=[_ok("done")], clock=clock)
    gw = _gw(
        [Target(p, model="claude-opus-4-8")],
        clock,
        on_event=lambda name, fields: events.append((name, fields)),
    )
    gw.complete(_req())
    names = [n for n, _ in events]
    assert "request" in names
    assert "success" in names


def test_empty_targets_rejected() -> None:
    with pytest.raises(ValueError, match="at least one target"):
        Gateway([], clock=ManualClock())
