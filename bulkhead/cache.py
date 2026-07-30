"""Response caching — exact and (optionally) semantic — with Clock-based TTL.

Repeated identical prompts are common (retries above the gateway, hot FAQs,
idempotent tool descriptions) and every avoided call is latency and dollars
saved. bulkhead ships two caches behind one :class:`Cache` protocol:

- :class:`ExactCache` keys on a stable SHA-256 of the *semantically relevant*
  request fields (``model``, ``system``, ``messages``, ``tools``, ``max_tokens``)
  serialized as canonical JSON (sorted keys). ``key``/``tenant``/``metadata`` are
  deliberately excluded — they are routing context, not content, so two tenants
  asking the identical question share a cache entry.
- :class:`SemanticCache` is optional: it embeds the request text with a
  dependency-free :class:`HashingEmbedder` and returns a stored response whose
  embedding is within a cosine-similarity threshold. Useful for near-duplicate
  prompts; off by default because it can serve an answer to a *different*
  question.

Two invariants, enforced and documented:

1. **Only clean text completions are cached.** A response with ``tool_calls`` is
   never stored — a tool call is a request to *act*, and replaying a stale action
   plan is wrong; the caller's agent loop must see live tool calls. Errors are
   likewise never cached (they raise before reaching the store).
2. **TTL is measured on the injected Clock**, so expiry is deterministic in tests.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, replace
from typing import Protocol

from .clock import Clock
from .types import Request, Response


def request_fingerprint(request: Request) -> str:
    """Stable SHA-256 over the semantically-relevant request fields.

    Uses canonical JSON (``sort_keys=True``, no whitespace) so logically-equal
    requests hash identically regardless of dict ordering. Excludes ``key``,
    ``tenant``, and ``metadata`` by construction — those do not change the answer.
    """
    payload = {
        "model": request.model,
        "max_tokens": request.max_tokens,
        "system": request.system,
        "messages": list(request.messages),
        "tools": list(request.tools),
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def is_cacheable(response: Response) -> bool:
    """Whether a response may be stored: clean text completions only.

    Responses carrying tool calls are never cached (see module docstring).
    """
    return not response.has_tool_calls


class Cache(Protocol):
    """A read-through response cache keyed by request."""

    def get(self, request: Request) -> Response | None:
        """Return a live cached response for ``request``, or ``None``."""
        ...

    def set(self, request: Request, response: Response) -> None:
        """Store ``response`` for ``request`` (no-op if not cacheable)."""
        ...


@dataclass
class _Entry:
    response: Response
    expires_at: float


class ExactCache:
    """Exact-match cache with TTL eviction on the injected clock.

    A hit returns the stored response with ``from_cache=True`` and
    ``served_by="cache"``. Entries past their TTL are treated as misses and
    dropped lazily on access.
    """

    def __init__(self, clock: Clock, *, ttl: float = 300.0) -> None:
        self._clock = clock
        self.ttl = ttl
        self._store: dict[str, _Entry] = {}

    def get(self, request: Request) -> Response | None:
        entry = self._store.get(request_fingerprint(request))
        if entry is None:
            return None
        if self._clock.now() >= entry.expires_at:
            del self._store[request_fingerprint(request)]
            return None
        return replace(entry.response, from_cache=True, served_by="cache")

    def set(self, request: Request, response: Response) -> None:
        if not is_cacheable(response):
            return
        self._store[request_fingerprint(request)] = _Entry(
            response=response, expires_at=self._clock.now() + self.ttl
        )

    def __len__(self) -> int:
        return len(self._store)


# --------------------------------------------------------------------------- #
# Semantic cache (optional, dependency-free embeddings)
# --------------------------------------------------------------------------- #


class Embedder(Protocol):
    """Turns request text into a fixed-dimension vector."""

    def embed(self, text: str) -> list[float]:
        ...


class HashingEmbedder:
    """A deterministic, offline embedder — pure stdlib, no model, no deps.

    Tokenizes on non-alphanumeric boundaries, hashes each token into one of
    ``dim`` buckets (the hashing trick), counts collisions, then L2-normalizes.
    It is *not* a semantic model — it captures lexical overlap, not meaning — but
    it is fully deterministic and dependency-free, which is exactly what a
    hermetic test and an offline demo need. The cosine geometry is real, so the
    :class:`SemanticCache` mechanics are exercised honestly.
    """

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim

    def embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for token in _tokenize(text):
            h = int(hashlib.sha1(token.encode("utf-8")).hexdigest(), 16)
            vec[h % self.dim] += 1.0
        norm = math.sqrt(sum(v * v for v in vec))
        if norm == 0.0:
            return vec
        return [v / norm for v in vec]


def _tokenize(text: str) -> list[str]:
    token, out = [], []
    for ch in text.lower():
        if ch.isalnum():
            token.append(ch)
        elif token:
            out.append("".join(token))
            token = []
    if token:
        out.append("".join(token))
    return out


def _cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


@dataclass
class _SemEntry:
    embedding: list[float]
    response: Response
    expires_at: float


class SemanticCache:
    """Near-duplicate cache: cosine-similarity lookup above a threshold.

    On :meth:`get` the request text is embedded and compared against stored
    embeddings; the most similar entry at or above ``threshold`` (and not
    expired) is returned with ``from_cache=True``. Linear scan — fine for the
    demo and tests; a production build would use an ANN index. Same two
    invariants as :class:`ExactCache`: tool-use responses are never stored, and
    TTL is on the injected clock.
    """

    def __init__(
        self,
        clock: Clock,
        embedder: Embedder | None = None,
        *,
        threshold: float = 0.95,
        ttl: float = 300.0,
    ) -> None:
        self._clock = clock
        self._embedder = embedder or HashingEmbedder()
        self.threshold = threshold
        self.ttl = ttl
        self._entries: list[_SemEntry] = []

    @staticmethod
    def _text_of(request: Request) -> str:
        parts = [request.system or ""]
        for m in request.messages:
            content = m.get("content", "")
            if isinstance(content, str):
                parts.append(content)
            elif isinstance(content, list):
                for block in content:
                    if isinstance(block, dict) and block.get("type") == "text":
                        parts.append(str(block.get("text", "")))
        return "\n".join(parts)

    def _evict_expired(self) -> None:
        now = self._clock.now()
        self._entries = [e for e in self._entries if now < e.expires_at]

    def get(self, request: Request) -> Response | None:
        self._evict_expired()
        if not self._entries:
            return None
        query = self._embedder.embed(self._text_of(request))
        best, best_sim = None, -1.0
        for entry in self._entries:
            sim = _cosine(query, entry.embedding)
            if sim > best_sim:
                best, best_sim = entry, sim
        if best is not None and best_sim >= self.threshold:
            return replace(best.response, from_cache=True, served_by="cache")
        return None

    def set(self, request: Request, response: Response) -> None:
        if not is_cacheable(response):
            return
        self._entries.append(
            _SemEntry(
                embedding=self._embedder.embed(self._text_of(request)),
                response=response,
                expires_at=self._clock.now() + self.ttl,
            )
        )

    def __len__(self) -> int:
        return len(self._entries)


__all__ = [
    "Cache",
    "ExactCache",
    "SemanticCache",
    "Embedder",
    "HashingEmbedder",
    "request_fingerprint",
    "is_cacheable",
]
