"""``python -m bulkhead`` — a narrated, credential-free demo of the gateway.

The default ``demo`` subcommand wires a :class:`~bulkhead.provider.FakeProvider`
(scripted to fail a couple of times then succeed, and to trip a circuit) and a
:class:`~bulkhead.clock.ManualClock` through a real :class:`~bulkhead.router.Gateway`,
then prints a step-by-step trace showing retries with backoff, a circuit trip and
recovery, a cache hit, and a failover to a backup target — all with zero network
and zero credentials. This is the fastest way to see the whole reliability story.

``--live`` instead builds an :class:`~bulkhead.provider.AnthropicProvider` and
runs one real request against AWS Bedrock (requires credentials). Like the
sibling repos, this stays a readable script, not an HTTP server.
"""

from __future__ import annotations

import argparse
import sys

from .budget import Budget
from .cache import ExactCache
from .circuit import CircuitConfig
from .clock import ManualClock, SystemClock
from .errors import RateLimitedError, TransientError
from .provider import AnthropicProvider, FakeProvider
from .ratelimit import RateLimiter
from .retry import RetryPolicy
from .router import Gateway, GatewayConfig, Target
from .types import ProviderName, Request, Response, Usage


def _req(text: str, *, key: str = "acme", max_tokens: int = 64) -> Request:
    return Request(
        messages=({"role": "user", "content": text},),
        model="claude-opus-4-8",
        max_tokens=max_tokens,
        key=key,
    )


def _ok(text: str, provider: str) -> Response:
    return Response(
        text=text,
        model="claude-opus-4-8",
        provider=provider,
        stop_reason="end_turn",
        usage=Usage(input_tokens=120, output_tokens=40),
        served_by=provider,
    )


def run_demo() -> int:
    """Drive the full reliability story offline and narrate every step."""
    clock = ManualClock()
    gateway_events: list[tuple[str, dict]] = []

    def on_event(name: str, fields: dict) -> None:
        gateway_events.append((name, fields))

    # Primary flakes twice (transient + rate-limited) then succeeds; backup is
    # a healthy fallback used when the primary's circuit is open.
    primary = FakeProvider(
        script=[
            TransientError("primary 503"),
            RateLimitedError("primary 429", retry_after=2.0),
            _ok("primary recovered and answered", "primary"),
        ],
        name="primary",
        clock=clock,
    )
    backup = FakeProvider(
        script=[_ok("backup answered", "backup")],
        name="backup",
        clock=clock,
    )

    gateway = Gateway(
        [
            Target(primary, model="claude-opus-4-8", key="primary"),
            Target(backup, model="claude-sonnet-5", key="backup"),
        ],
        clock=clock,
        config=GatewayConfig(
            retry=RetryPolicy(max_attempts=4, base_delay=0.5, max_delay=8.0),
            circuit=CircuitConfig(failure_threshold=3, recovery_timeout=10.0),
            seed=7,
        ),
        cache=ExactCache(clock, ttl=300.0),
        budget=Budget(caps={"acme": 5.0}),
        rate_limiter=RateLimiter(clock, rpm=120, tpm=100_000),
        on_event=on_event,
    )

    print("bulkhead — offline reliability demo (no network, no credentials)\n")
    print("=" * 64)

    # 1) Retry-then-success: the primary fails twice, backoff sleeps on the
    #    virtual clock, and the third attempt succeeds.
    print("\n[1] Flaky primary: retry with backoff until it recovers")
    r1 = gateway.complete(_req("what is a bulkhead?"))
    print(f"    answer     : {r1.text!r}")
    print(f"    served_by  : {r1.served_by}")
    print(f"    attempts   : {r1.attempts}  (2 failures + 1 success)")
    print(f"    virtual t  : {clock.now():.2f}s slept across backoffs")
    print(f"    provider   : primary was called {primary.calls} times")

    # 2) Cache hit: the identical request never touches the provider.
    print("\n[2] Identical request: served from cache, provider untouched")
    calls_before = primary.calls
    r2 = gateway.complete(_req("what is a bulkhead?"))
    print(f"    from_cache : {r2.from_cache}")
    print(f"    served_by  : {r2.served_by}")
    print(f"    provider   : primary calls unchanged ({calls_before} -> {primary.calls})")

    # 3) Circuit trip + failover: a new, always-failing primary trips its
    #    breaker; the gateway fails over to the healthy backup.
    print("\n[3] Primary hard-down: circuit trips, gateway fails over to backup")
    down_primary = FakeProvider(
        script=[TransientError("primary down")],  # repeats forever
        name="primary",
        clock=clock,
    )
    gw2 = Gateway(
        [
            Target(down_primary, model="claude-opus-4-8", key="primary"),
            Target(backup, model="claude-sonnet-5", key="backup"),
        ],
        clock=clock,
        config=GatewayConfig(
            retry=RetryPolicy(max_attempts=2, base_delay=0.5, max_delay=4.0),
            circuit=CircuitConfig(failure_threshold=2, recovery_timeout=10.0),
            seed=7,
        ),
        on_event=on_event,
    )
    backup2 = FakeProvider(script=[_ok("backup answered", "backup")], name="backup", clock=clock)
    gw2.targets[1] = Target(backup2, model="claude-sonnet-5", key="backup")
    r3 = gw2.complete(_req("summarize the CAP theorem"))
    print(f"    answer     : {r3.text!r}")
    print(f"    served_by  : {r3.served_by}  (failed over)")
    snap = gw2.metrics.snapshot()
    print(f"    failovers  : {snap.failovers}")
    print(f"    trips      : {snap.circuit_trips}")

    # 4) Metrics snapshot for the first gateway.
    print("\n[4] Metrics (first gateway)")
    print(gateway.metrics.snapshot().to_markdown())

    print("\n" + "=" * 64)
    print(f"emitted {len(gateway_events)} structured events across both gateways")
    print("done — every step above ran with zero real time and zero network.")
    return 0


def run_live(prompt: str) -> int:
    """Run a single real request against Bedrock (requires credentials)."""
    provider = AnthropicProvider()
    gateway = Gateway(
        [Target(provider, key=ProviderName.ANTHROPIC.value)],
        clock=SystemClock(),
        config=GatewayConfig(retry=RetryPolicy(max_attempts=3)),
    )
    request = Request(
        messages=({"role": "user", "content": prompt},),
        max_tokens=256,
        key="cli",
    )
    response = gateway.complete(request)
    print(response.text)
    print(f"\n[served_by={response.served_by} attempts={response.attempts} "
          f"tokens={response.usage.total_tokens}]", file=sys.stderr)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="bulkhead", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command")

    demo = sub.add_parser("demo", help="offline reliability demo (default)")
    demo.add_argument(
        "--live",
        metavar="PROMPT",
        help="instead of the offline demo, run one real Bedrock request with this prompt",
    )

    args = parser.parse_args(argv)
    if args.command in (None, "demo"):
        live = getattr(args, "live", None)
        if live:
            return run_live(live)
        return run_demo()
    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
