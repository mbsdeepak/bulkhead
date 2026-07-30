"""The Clock seam: SystemClock is monotonic; ManualClock is deterministic."""

from __future__ import annotations

from bulkhead.clock import Clock, ManualClock, SystemClock


def test_manual_clock_starts_at_zero_by_default() -> None:
    clock = ManualClock()
    assert clock.now() == 0.0


def test_manual_clock_sleep_advances_virtual_time_and_records() -> None:
    clock = ManualClock(start=100.0)
    clock.sleep(2.5)
    clock.sleep(0.5)
    assert clock.now() == 103.0
    assert clock.slept == [2.5, 0.5]


def test_manual_clock_advance_does_not_record_sleep() -> None:
    clock = ManualClock()
    clock.advance(10.0)
    assert clock.now() == 10.0
    assert clock.slept == []


def test_manual_clock_negative_sleep_clamped_to_zero() -> None:
    clock = ManualClock()
    clock.sleep(-5.0)
    assert clock.now() == 0.0
    assert clock.slept == [0.0]


def test_system_clock_is_monotonic_and_satisfies_protocol() -> None:
    clock = SystemClock()
    assert isinstance(clock, Clock)
    t0 = clock.now()
    clock.sleep(0)  # zero sleep must not block
    t1 = clock.now()
    assert t1 >= t0


def test_manual_clock_satisfies_protocol() -> None:
    assert isinstance(ManualClock(), Clock)
