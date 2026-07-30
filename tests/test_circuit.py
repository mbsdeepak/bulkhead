"""Circuit breaker: every state transition driven by a ManualClock."""

from __future__ import annotations

import pytest

from bulkhead.circuit import CircuitBreaker, CircuitConfig, CircuitRegistry, CircuitState
from bulkhead.clock import ManualClock
from bulkhead.errors import CircuitOpenError, TransientError


def _breaker(clock: ManualClock, **kw) -> CircuitBreaker:
    cfg = CircuitConfig(**{"failure_threshold": 3, "recovery_timeout": 10.0, **kw})
    return CircuitBreaker(cfg, clock, name="t")


def test_starts_closed() -> None:
    assert _breaker(ManualClock()).state is CircuitState.CLOSED


def test_closed_to_open_at_failure_threshold() -> None:
    clock = ManualClock()
    cb = _breaker(clock, failure_threshold=3)
    cb.record_failure()
    cb.record_failure()
    assert cb.state is CircuitState.CLOSED
    cb.record_failure()
    assert cb.state is CircuitState.OPEN
    assert cb.trips == 1


def test_success_resets_closed_failure_count() -> None:
    clock = ManualClock()
    cb = _breaker(clock, failure_threshold=3)
    cb.record_failure()
    cb.record_failure()
    cb.record_success()  # resets the streak
    cb.record_failure()
    cb.record_failure()
    assert cb.state is CircuitState.CLOSED


def test_open_rejects_calls_via_call() -> None:
    clock = ManualClock()
    cb = _breaker(clock, failure_threshold=1)
    cb.record_failure()
    assert cb.state is CircuitState.OPEN
    with pytest.raises(CircuitOpenError):
        cb.call(lambda: "should not run")


def test_open_to_half_open_after_recovery_timeout() -> None:
    clock = ManualClock()
    cb = _breaker(clock, failure_threshold=1, recovery_timeout=10.0)
    cb.record_failure()
    assert cb.state is CircuitState.OPEN
    clock.advance(9.9)
    assert cb.state is CircuitState.OPEN  # not yet
    clock.advance(0.1)
    assert cb.state is CircuitState.HALF_OPEN  # window elapsed


def test_half_open_to_closed_on_success_threshold() -> None:
    clock = ManualClock()
    cb = _breaker(clock, failure_threshold=1, recovery_timeout=10.0, success_threshold=2)
    cb.record_failure()
    clock.advance(10.0)
    assert cb.state is CircuitState.HALF_OPEN
    cb.allow()
    cb.record_success()
    assert cb.state is CircuitState.HALF_OPEN  # need 2
    cb.allow()
    cb.record_success()
    assert cb.state is CircuitState.CLOSED


def test_half_open_to_open_on_failure_restarts_window() -> None:
    clock = ManualClock()
    cb = _breaker(clock, failure_threshold=1, recovery_timeout=10.0)
    cb.record_failure()
    clock.advance(10.0)
    assert cb.state is CircuitState.HALF_OPEN
    cb.allow()
    cb.record_failure()  # probe failed
    assert cb.state is CircuitState.OPEN
    assert cb.trips == 2
    # Window restarted from the re-trip time.
    clock.advance(9.9)
    assert cb.state is CircuitState.OPEN


def test_half_open_bounds_concurrent_probes() -> None:
    clock = ManualClock()
    cb = _breaker(clock, failure_threshold=1, recovery_timeout=5.0, half_open_max_calls=1)
    cb.record_failure()
    clock.advance(5.0)
    assert cb.allow() is True   # first probe admitted
    assert cb.allow() is False  # second probe blocked until the first resolves


def test_call_records_success_and_failure() -> None:
    clock = ManualClock()
    cb = _breaker(clock, failure_threshold=2)
    assert cb.call(lambda: 42) == 42
    with pytest.raises(TransientError):
        cb.call(lambda: (_ for _ in ()).throw(TransientError("x")))
    assert cb.state is CircuitState.CLOSED  # one failure, threshold is 2


def test_registry_returns_independent_breakers_per_key() -> None:
    clock = ManualClock()
    reg = CircuitRegistry(CircuitConfig(failure_threshold=1), clock)
    a = reg.get("a")
    b = reg.get("b")
    assert a is not b
    assert reg.get("a") is a  # stable
    a.record_failure()
    assert a.state is CircuitState.OPEN
    assert b.state is CircuitState.CLOSED  # unaffected
