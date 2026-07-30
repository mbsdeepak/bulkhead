"""Cost governance: per-key USD accounting and spend caps.

An LLM gateway that can retry, fail over, and hedge can also quietly multiply
spend. bulkhead makes cost a first-class, enforced dimension. Pricing follows the
same shape as the sibling ``gauntlet`` repo: a small per-model :class:`Price`
table in USD per 1M tokens, with lookup that tolerates the Bedrock
``anthropic.`` prefix so a Bedrock id resolves to the same row as its direct
counterpart.

A :class:`CostMeter` accumulates realized usage → USD per key. A :class:`Budget`
wraps a meter with per-key caps and refuses — via
:class:`~bulkhead.errors.BudgetExceededError`, on a *precheck before the call* —
any request whose estimated cost would push a key over its cap. The gateway
never spends money it has already decided not to.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .errors import BudgetExceededError
from .types import Usage


@dataclass(frozen=True)
class Price:
    """List price in USD per 1,000,000 tokens."""

    input_per_mtok: float
    output_per_mtok: float


# List prices (USD / 1M tokens). Bedrock and other resellers may charge
# differently — treat these as an estimate, not a billing source of truth.
PRICES: dict[str, Price] = {
    "claude-opus-4-8": Price(5.0, 25.0),
    "claude-sonnet-5": Price(3.0, 15.0),
    "claude-haiku-4-5": Price(1.0, 5.0),
}


def _canonical(model: str) -> str:
    """Strip the Bedrock ``anthropic.`` prefix for price-table lookup."""
    return model[len("anthropic.") :] if model.startswith("anthropic.") else model


def price_for(model: str) -> Price | None:
    """Return the price row for a model id, or ``None`` if unknown."""
    return PRICES.get(_canonical(model))


def usd_cost(model: str, usage: Usage) -> float:
    """Convert token usage to an estimated USD cost.

    Returns ``0.0`` for models not in the table (e.g. the fake provider), since
    there is no meaningful price to apply. Callers that must surface an unknown
    price should check :func:`price_for` explicitly.
    """
    price = price_for(model)
    if price is None:
        return 0.0
    return (
        usage.input_tokens / 1_000_000 * price.input_per_mtok
        + usage.output_tokens / 1_000_000 * price.output_per_mtok
    )


@dataclass
class CostMeter:
    """Accumulates realized USD spend and token usage, per key and overall."""

    spend_by_key: dict[str, float] = field(default_factory=dict)
    usage_by_key: dict[str, Usage] = field(default_factory=dict)

    def record(self, key: str, model: str, usage: Usage) -> float:
        """Charge ``usage`` on ``model`` to ``key``; return the USD delta."""
        cost = usd_cost(model, usage)
        self.spend_by_key[key] = self.spend_by_key.get(key, 0.0) + cost
        self.usage_by_key[key] = self.usage_by_key.get(key, Usage()) + usage
        return cost

    def spent(self, key: str) -> float:
        """Total USD charged to ``key`` so far."""
        return self.spend_by_key.get(key, 0.0)

    @property
    def total(self) -> float:
        return sum(self.spend_by_key.values())


class Budget:
    """Per-key USD spend caps enforced as a precheck.

    Caps are set per key; a key with no explicit cap uses ``default_cap``
    (``None`` means unlimited). :meth:`check` is called *before* a request goes
    out: it estimates the call's cost from a token estimate and raises
    :class:`~bulkhead.errors.BudgetExceededError` if adding it would exceed the
    key's cap. :meth:`charge` records realized spend after a successful call.

    The estimate is deliberately conservative: it prices ``est_input`` +
    ``max_tokens`` (assuming the model may emit its full allowance), so the gate
    errs toward *not* overspending.
    """

    def __init__(
        self,
        meter: CostMeter | None = None,
        *,
        caps: dict[str, float] | None = None,
        default_cap: float | None = None,
    ) -> None:
        self.meter = meter or CostMeter()
        self.caps = dict(caps or {})
        self.default_cap = default_cap

    def cap_for(self, key: str) -> float | None:
        return self.caps.get(key, self.default_cap)

    def estimate(self, model: str, est_input_tokens: int, max_tokens: int) -> float:
        """Worst-case USD estimate: input + full output allowance."""
        return usd_cost(model, Usage(input_tokens=est_input_tokens, output_tokens=max_tokens))

    def check(self, key: str, model: str, est_input_tokens: int, max_tokens: int) -> None:
        """Raise if this call would push ``key`` past its cap."""
        cap = self.cap_for(key)
        if cap is None:
            return
        projected = self.meter.spent(key) + self.estimate(model, est_input_tokens, max_tokens)
        if projected > cap:
            raise BudgetExceededError(
                f"budget for key {key!r} would be exceeded: "
                f"projected ${projected:.4f} > cap ${cap:.4f}"
            )

    def charge(self, key: str, model: str, usage: Usage) -> float:
        """Record realized spend after a successful call; return the delta."""
        return self.meter.record(key, model, usage)


__all__ = [
    "Price",
    "PRICES",
    "price_for",
    "usd_cost",
    "CostMeter",
    "Budget",
]
