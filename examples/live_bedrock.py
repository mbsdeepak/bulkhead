"""Live example — one real request through the gateway against AWS Bedrock.

Requires AWS credentials with Bedrock access. Configuration is by environment,
matching the sibling repos::

    export BULKHEAD_PROVIDER=bedrock          # default; "anthropic" for the direct API
    export AWS_REGION=us-east-1
    export BULKHEAD_MODEL=claude-opus-4-8      # resolves to anthropic.claude-opus-4-8
    uv run python examples/live_bedrock.py "Explain the bulkhead pattern in one sentence."

The gateway here wraps the real provider with a retry policy and a budget cap, so
even this one-shot call gets bounded cost and automatic retry on transient 5xx/429.
"""

from __future__ import annotations

import sys

from bulkhead import (
    AnthropicProvider,
    Budget,
    Gateway,
    GatewayConfig,
    Request,
    RetryPolicy,
    SystemClock,
    Target,
)


def main() -> int:
    prompt = sys.argv[1] if len(sys.argv) > 1 else "Explain the bulkhead pattern in one sentence."

    provider = AnthropicProvider()  # Bedrock by default; reads env for config.
    gateway = Gateway(
        [Target(provider, key="bedrock-opus")],
        clock=SystemClock(),
        config=GatewayConfig(retry=RetryPolicy(max_attempts=3, base_delay=1.0)),
        budget=Budget(caps={"cli": 0.50}),  # refuse anything projected over 50 cents
    )

    request = Request(
        messages=({"role": "user", "content": prompt},),
        max_tokens=256,
        key="cli",
    )
    response = gateway.complete(request)

    print(response.text)
    print(
        f"\n[served_by={response.served_by} attempts={response.attempts} "
        f"in={response.usage.input_tokens} out={response.usage.output_tokens} "
        f"cost=${gateway.metrics.snapshot().total_cost_usd:.4f}]",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
