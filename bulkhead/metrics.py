"""Lightweight in-memory metrics for the gateway.

A gateway is only as trustworthy as its visibility, so :class:`Metrics` keeps a
small set of counters the router bumps as it works: total requests, retries,
circuit trips, cache hits/misses, failovers, hedge wins, realized USD, and
per-target success/failure. It is intentionally not a Prometheus client — it is
a plain object you can snapshot (:meth:`snapshot`) into an immutable
:class:`Snapshot`, dump to a dict, or render as Markdown for a report. Wiring a
real metrics backend is a matter of forwarding the same increments.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Snapshot:
    """An immutable point-in-time view of the counters."""

    requests: int
    retries: int
    circuit_trips: int
    cache_hits: int
    cache_misses: int
    failovers: int
    hedge_wins: int
    errors: int
    total_cost_usd: float
    success_by_target: dict[str, int]
    failure_by_target: dict[str, int]

    @property
    def cache_hit_rate(self) -> float:
        looked = self.cache_hits + self.cache_misses
        return self.cache_hits / looked if looked else 0.0

    def to_dict(self) -> dict[str, object]:
        return {
            "requests": self.requests,
            "retries": self.retries,
            "circuit_trips": self.circuit_trips,
            "cache_hits": self.cache_hits,
            "cache_misses": self.cache_misses,
            "cache_hit_rate": round(self.cache_hit_rate, 4),
            "failovers": self.failovers,
            "hedge_wins": self.hedge_wins,
            "errors": self.errors,
            "total_cost_usd": round(self.total_cost_usd, 6),
            "success_by_target": dict(self.success_by_target),
            "failure_by_target": dict(self.failure_by_target),
        }

    def to_markdown(self) -> str:
        lines = [
            "| Metric | Value |",
            "|---|---|",
            f"| Requests | {self.requests} |",
            f"| Retries | {self.retries} |",
            f"| Circuit trips | {self.circuit_trips} |",
            f"| Cache hits / misses | {self.cache_hits} / {self.cache_misses} |",
            f"| Cache hit rate | {self.cache_hit_rate:.1%} |",
            f"| Failovers | {self.failovers} |",
            f"| Hedge wins | {self.hedge_wins} |",
            f"| Errors | {self.errors} |",
            f"| Total cost | ${self.total_cost_usd:.4f} |",
        ]
        for target in sorted(set(self.success_by_target) | set(self.failure_by_target)):
            ok = self.success_by_target.get(target, 0)
            bad = self.failure_by_target.get(target, 0)
            lines.append(f"| `{target}` success / failure | {ok} / {bad} |")
        return "\n".join(lines)


@dataclass
class Metrics:
    """Mutable counters the gateway increments during a request."""

    requests: int = 0
    retries: int = 0
    circuit_trips: int = 0
    cache_hits: int = 0
    cache_misses: int = 0
    failovers: int = 0
    hedge_wins: int = 0
    errors: int = 0
    total_cost_usd: float = 0.0
    success_by_target: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    failure_by_target: dict[str, int] = field(default_factory=lambda: defaultdict(int))

    def record_success(self, target: str) -> None:
        self.success_by_target[target] += 1

    def record_failure(self, target: str) -> None:
        self.failure_by_target[target] += 1

    def add_cost(self, usd: float) -> None:
        self.total_cost_usd += usd

    def snapshot(self) -> Snapshot:
        return Snapshot(
            requests=self.requests,
            retries=self.retries,
            circuit_trips=self.circuit_trips,
            cache_hits=self.cache_hits,
            cache_misses=self.cache_misses,
            failovers=self.failovers,
            hedge_wins=self.hedge_wins,
            errors=self.errors,
            total_cost_usd=self.total_cost_usd,
            success_by_target=dict(self.success_by_target),
            failure_by_target=dict(self.failure_by_target),
        )


__all__ = ["Metrics", "Snapshot"]
