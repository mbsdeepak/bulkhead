"""Rate limiting: deterministic bucket refill, RPM/TPM, block vs raise."""

from __future__ import annotations

import pytest

from bulkhead.clock import ManualClock
from bulkhead.errors import RateLimitExceededError
from bulkhead.ratelimit import Mode, RateLimiter, TokenBucket


def test_bucket_starts_full() -> None:
    clock = ManualClock()
    b = TokenBucket(capacity=10, refill_rate=1, clock=clock)
    assert b.level == 10


def test_bucket_take_deducts_when_available() -> None:
    clock = ManualClock()
    b = TokenBucket(capacity=10, refill_rate=1, clock=clock)
    assert b.take(4) is True
    assert b.level == 6
    assert b.take(7) is False  # not enough
    assert b.level == 6


def test_bucket_refills_over_virtual_time_and_caps_at_capacity() -> None:
    clock = ManualClock()
    b = TokenBucket(capacity=10, refill_rate=2, clock=clock)  # 2 tokens/sec
    b.take(10)
    assert b.level == 0
    clock.advance(3)
    assert b.level == 6  # 3s * 2/s
    clock.advance(100)
    assert b.level == 10  # capped


def test_time_until_computes_wait() -> None:
    clock = ManualClock()
    b = TokenBucket(capacity=10, refill_rate=2, clock=clock)
    b.take(10)
    assert b.time_until(4) == pytest.approx(2.0)  # 4 tokens / 2 per sec
    assert b.time_until(0) == 0.0


def test_rpm_enforced_in_raise_mode() -> None:
    clock = ManualClock()
    rl = RateLimiter(clock, rpm=60, tpm=1_000_000, mode=Mode.RAISE, burst_rpm=2)
    rl.acquire("k", tokens=1)
    rl.acquire("k", tokens=1)
    with pytest.raises(RateLimitExceededError):
        rl.acquire("k", tokens=1)  # burst of 2 exhausted


def test_tpm_enforced_in_raise_mode() -> None:
    clock = ManualClock()
    rl = RateLimiter(clock, rpm=1_000_000, tpm=100, mode=Mode.RAISE, burst_tpm=100)
    rl.acquire("k", tokens=80)
    with pytest.raises(RateLimitExceededError):
        rl.acquire("k", tokens=40)  # only 20 tokens left


def test_block_mode_sleeps_until_capacity() -> None:
    clock = ManualClock()
    # 60 rpm => 1 req/sec refill, burst of 1.
    rl = RateLimiter(clock, rpm=60, tpm=1_000_000, mode=Mode.BLOCK, burst_rpm=1)
    rl.acquire("k", tokens=1)  # consumes the one available
    rl.acquire("k", tokens=1)  # must wait ~1s for a refill
    assert clock.now() == pytest.approx(1.0)
    assert rl.waited == pytest.approx(1.0)


def test_block_mode_raises_when_wait_exceeds_max_wait() -> None:
    clock = ManualClock()
    rl = RateLimiter(clock, rpm=60, tpm=1_000_000, mode=Mode.BLOCK, burst_rpm=1, max_wait=0.5)
    rl.acquire("k", tokens=1)
    with pytest.raises(RateLimitExceededError):
        rl.acquire("k", tokens=1)  # needs ~1s but max_wait is 0.5s


def test_keys_are_independent() -> None:
    clock = ManualClock()
    rl = RateLimiter(clock, rpm=60, tpm=1_000_000, mode=Mode.RAISE, burst_rpm=1)
    rl.acquire("a", tokens=1)
    rl.acquire("b", tokens=1)  # different key, own bucket
    with pytest.raises(RateLimitExceededError):
        rl.acquire("a", tokens=1)
