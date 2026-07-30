"""Offline gateway demo — the full reliability story, no credentials, no network.

Run it::

    uv run python examples/gateway_demo.py

It wires a scripted :class:`~bulkhead.provider.FakeProvider` and a
:class:`~bulkhead.clock.ManualClock` through a real
:class:`~bulkhead.router.Gateway` and narrates retries, a cache hit, a circuit
trip, and a failover — with zero real time elapsed. This is just a thin wrapper
around :func:`bulkhead.cli.run_demo`, which is the same code ``python -m bulkhead``
runs.
"""

from __future__ import annotations

from bulkhead.cli import run_demo

if __name__ == "__main__":
    raise SystemExit(run_demo())
