"""Budget: price-table math, per-key accumulation, cap enforcement."""

from __future__ import annotations

import pytest

from bulkhead.budget import Budget, CostMeter, price_for, usd_cost
from bulkhead.errors import BudgetExceededError
from bulkhead.types import Usage


def test_opus_cost_known_value() -> None:
    # 1M input + 1M output on Opus 4.8 = $5 + $25 = $30.
    assert usd_cost("claude-opus-4-8", Usage(1_000_000, 1_000_000)) == pytest.approx(30.0)


def test_sonnet_and_haiku_prices() -> None:
    m = Usage(1_000_000, 1_000_000)
    assert usd_cost("claude-sonnet-5", m) == pytest.approx(18.0)
    assert usd_cost("claude-haiku-4-5", m) == pytest.approx(6.0)


def test_bedrock_prefix_resolves_to_same_price() -> None:
    assert usd_cost("anthropic.claude-opus-4-8", Usage(1_000_000, 0)) == pytest.approx(5.0)
    assert price_for("anthropic.claude-sonnet-5") is not None


def test_unknown_model_is_zero_cost() -> None:
    assert usd_cost("fake", Usage(999, 999)) == 0.0
    assert price_for("fake") is None


def test_cost_meter_accumulates_per_key() -> None:
    meter = CostMeter()
    meter.record("a", "claude-opus-4-8", Usage(1_000_000, 0))  # $5
    meter.record("a", "claude-opus-4-8", Usage(1_000_000, 0))  # $5
    meter.record("b", "claude-opus-4-8", Usage(1_000_000, 0))  # $5
    assert meter.spent("a") == pytest.approx(10.0)
    assert meter.spent("b") == pytest.approx(5.0)
    assert meter.total == pytest.approx(15.0)
    assert meter.usage_by_key["a"] == Usage(2_000_000, 0)


def test_budget_allows_under_cap() -> None:
    budget = Budget(caps={"k": 1.0})
    # Estimate for 100 in + 100 out on opus is tiny; well under $1.
    budget.check("k", "claude-opus-4-8", est_input_tokens=100, max_tokens=100)


def test_budget_raises_when_projection_exceeds_cap() -> None:
    budget = Budget(caps={"k": 0.001})
    with pytest.raises(BudgetExceededError):
        # 1M output allowance on opus projects to $25, far over $0.001.
        budget.check("k", "claude-opus-4-8", est_input_tokens=0, max_tokens=1_000_000)


def test_budget_accounts_prior_spend_in_projection() -> None:
    meter = CostMeter()
    meter.record("k", "claude-opus-4-8", Usage(0, 1_000_000))  # already spent $25
    budget = Budget(meter, caps={"k": 26.0})
    # A tiny new call whose worst-case pushes past $26 must be refused.
    with pytest.raises(BudgetExceededError):
        budget.check("k", "claude-opus-4-8", est_input_tokens=0, max_tokens=100_000)  # +$2.5


def test_no_cap_means_unlimited() -> None:
    budget = Budget(default_cap=None)
    budget.check("anyone", "claude-opus-4-8", est_input_tokens=10**9, max_tokens=10**9)


def test_charge_records_realized_spend() -> None:
    budget = Budget(caps={"k": 100.0})
    delta = budget.charge("k", "claude-opus-4-8", Usage(1_000_000, 0))
    assert delta == pytest.approx(5.0)
    assert budget.meter.spent("k") == pytest.approx(5.0)
