"""Retry: seeded full-jitter backoff, Retry-After, exhaustion, non-retryable."""

from __future__ import annotations

import random

import pytest

from bulkhead.clock import ManualClock
from bulkhead.errors import RateLimitedError, TerminalError, TransientError
from bulkhead.retry import RetryPolicy, RetryStats, call_with_retry


def _always_fail(exc: Exception):
    def fn():
        raise exc

    return fn


def test_nominal_delay_grows_exponentially_and_caps() -> None:
    policy = RetryPolicy(base_delay=1.0, multiplier=2.0, max_delay=10.0)
    assert policy.nominal_delay(0) == 1.0
    assert policy.nominal_delay(1) == 2.0
    assert policy.nominal_delay(2) == 4.0
    assert policy.nominal_delay(10) == 10.0  # capped


def test_succeeds_on_third_attempt_after_two_transient_failures() -> None:
    clock = ManualClock()
    rng = random.Random(0)
    calls = {"n": 0}

    def fn():
        calls["n"] += 1
        if calls["n"] < 3:
            raise TransientError("boom")
        return "ok"

    stats = RetryStats()
    result = call_with_retry(fn, RetryPolicy(max_attempts=5), clock, rng, stats=stats)
    assert result == "ok"
    assert calls["n"] == 3
    assert stats.attempts == 3
    assert len(clock.slept) == 2  # two backoff sleeps before the win


def test_full_jitter_backoff_sequence_is_deterministic_with_seed() -> None:
    clock = ManualClock()
    policy = RetryPolicy(max_attempts=4, base_delay=1.0, multiplier=2.0, max_delay=100.0)
    # Reproduce the exact uniform draws the retry loop will make.
    ref = random.Random(1234)
    expected = [
        ref.uniform(0.0, policy.nominal_delay(0)),
        ref.uniform(0.0, policy.nominal_delay(1)),
        ref.uniform(0.0, policy.nominal_delay(2)),
    ]
    with pytest.raises(TransientError):
        call_with_retry(_always_fail(TransientError("x")), policy, clock, random.Random(1234))
    assert clock.slept == pytest.approx(expected)


def test_jitter_within_bounds() -> None:
    clock = ManualClock()
    policy = RetryPolicy(max_attempts=6, base_delay=1.0, multiplier=2.0, max_delay=8.0)
    with pytest.raises(TransientError):
        call_with_retry(_always_fail(TransientError("x")), policy, clock, random.Random(99))
    for attempt, slept in enumerate(clock.slept):
        assert 0.0 <= slept <= policy.nominal_delay(attempt)


def test_retry_after_is_honored_over_computed_backoff() -> None:
    clock = ManualClock()
    policy = RetryPolicy(max_attempts=2, base_delay=100.0, max_delay=50.0)
    err = RateLimitedError("429", retry_after=3.0)
    with pytest.raises(RateLimitedError):
        call_with_retry(_always_fail(err), policy, clock, random.Random(0))
    # Exactly one backoff, equal to the honored retry_after (not the big base_delay).
    assert clock.slept == [3.0]


def test_retry_after_capped_by_max_delay() -> None:
    clock = ManualClock()
    policy = RetryPolicy(max_attempts=2, base_delay=1.0, max_delay=5.0)
    err = RateLimitedError("429", retry_after=999.0)
    with pytest.raises(RateLimitedError):
        call_with_retry(_always_fail(err), policy, clock, random.Random(0))
    assert clock.slept == [5.0]


def test_gives_up_after_max_attempts_and_raises_last_error() -> None:
    clock = ManualClock()
    stats = RetryStats()
    with pytest.raises(TransientError):
        call_with_retry(
            _always_fail(TransientError("nope")),
            RetryPolicy(max_attempts=3),
            clock,
            random.Random(0),
            stats=stats,
        )
    assert stats.attempts == 3
    assert len(clock.slept) == 2  # sleeps happen between attempts, not after the last


def test_non_retryable_raises_immediately_without_sleeping() -> None:
    clock = ManualClock()
    stats = RetryStats()
    with pytest.raises(TerminalError):
        call_with_retry(
            _always_fail(TerminalError("400")),
            RetryPolicy(max_attempts=5),
            clock,
            random.Random(0),
            stats=stats,
        )
    assert stats.attempts == 1
    assert clock.slept == []


def test_single_attempt_policy_never_sleeps() -> None:
    clock = ManualClock()
    with pytest.raises(TransientError):
        call_with_retry(
            _always_fail(TransientError("x")),
            RetryPolicy(max_attempts=1),
            clock,
            random.Random(0),
        )
    assert clock.slept == []
