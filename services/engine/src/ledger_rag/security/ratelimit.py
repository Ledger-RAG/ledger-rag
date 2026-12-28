"""Per-tenant and per-principal token-bucket quotas with separate chat, voice and admin buckets.

``RateLimiter`` is the extension point. ``InMemoryRateLimiter`` is correct for one process.
Before scaling to several replicas, implement the protocol against a shared store (Redis or
Valkey): run the same refill-and-take arithmetic inside one atomic Lua script per key so two
replicas cannot both spend the last token, and keep the fail-closed behavior on store errors
(AGENTS.md: no silent fallback after provider or index failures).

A request spends one token from the principal bucket and one from the tenant bucket, atomically:
if either is empty nothing is spent. A noisy principal therefore cannot drain its tenant, and a
tenant ceiling still holds when it has many principals. Tenant ids and subjects appear only as
in-memory keys, never in metadata returned to callers.
"""

import math
import time
from collections import OrderedDict
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Literal, Protocol, runtime_checkable

from fastapi import HTTPException

Scope = Literal["principal", "tenant"]
DenyReason = Literal["rate_limited", "capacity_exhausted", "cost_exceeds_capacity"]


# Role of the phone service. Any reader may ask with profile=voice, but only this role spends
# the voice quota and the slots reserved for calls.
VOICE_ROLE = "voice"


class Bucket(StrEnum):
    CHAT = "chat"
    VOICE = "voice"
    ADMIN = "admin"


@dataclass(frozen=True)
class BucketPolicy:
    """``capacity`` is the burst size; ``refill_per_second`` the sustained rate."""

    capacity: int
    refill_per_second: float

    def __post_init__(self) -> None:
        if self.capacity < 1 or not self.refill_per_second > 0:
            raise ValueError("Bucket capacity and refill rate must be positive")

    @classmethod
    def per_minute(cls, limit: int, burst: int | None = None) -> "BucketPolicy":
        if burst is not None and burst < 1:
            raise ValueError("Burst must be at least one token")
        return cls(capacity=limit if burst is None else burst, refill_per_second=limit / 60)


@dataclass(frozen=True)
class BucketLimits:
    principal: BucketPolicy
    tenant: BucketPolicy


def default_limits() -> dict[Bucket, BucketLimits]:
    return {
        Bucket.CHAT: BucketLimits(BucketPolicy.per_minute(60), BucketPolicy.per_minute(600)),
        Bucket.VOICE: BucketLimits(BucketPolicy.per_minute(30), BucketPolicy.per_minute(300)),
        Bucket.ADMIN: BucketLimits(BucketPolicy.per_minute(30), BucketPolicy.per_minute(120)),
    }


@dataclass(frozen=True)
class RateLimitDecision:
    allowed: bool
    limit: int
    remaining: int
    reset_seconds: int
    retry_after_seconds: int | None
    bucket: Bucket
    # The most restrictive scope: the one that denied, or has the least headroom when allowed.
    scope: Scope
    reason: DenyReason | None = None

    def headers(self) -> dict[str, str]:
        """Standard quota headers. Reset is whole seconds until the bucket is full again."""
        headers = {
            "X-RateLimit-Limit": str(self.limit),
            "X-RateLimit-Remaining": str(self.remaining),
            "X-RateLimit-Reset": str(self.reset_seconds),
        }
        if self.retry_after_seconds is not None:
            headers["Retry-After"] = str(self.retry_after_seconds)
        return headers

    def raise_if_denied(self) -> None:
        if self.allowed:
            return
        if self.reason == "capacity_exhausted":
            raise HTTPException(503, "Rate limiter capacity exhausted", headers=self.headers())
        if self.reason == "cost_exceeds_capacity":
            raise HTTPException(400, "Request cost exceeds quota capacity", headers=self.headers())
        raise HTTPException(429, "Rate limit exceeded", headers=self.headers())


@runtime_checkable
class RateLimiter(Protocol):
    async def acquire(
        self, bucket: Bucket, tenant_id: str, subject: str, cost: int = 1
    ) -> RateLimitDecision: ...


_EVICTION_SCAN = 256


class _State:
    __slots__ = ("tokens", "updated")

    def __init__(self, tokens: float, updated: float) -> None:
        self.tokens = tokens
        self.updated = updated


class InMemoryRateLimiter:
    """Single-process limiter. ``acquire`` has no await between read and write, so it is atomic
    under asyncio; do not call ``try_acquire`` from multiple threads."""

    def __init__(
        self,
        limits: Mapping[Bucket, BucketLimits] | None = None,
        *,
        capacity: int = 50_000,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if capacity < 2:
            # One request can create a principal key and a tenant key at once.
            raise ValueError("Limiter key capacity must be at least 2")
        merged = default_limits()
        merged.update(limits or {})
        self.limits = merged
        self.capacity = capacity
        self.clock = clock
        # Ordered by last touch; the front is the idlest key.
        self._states: OrderedDict[tuple[str, ...], _State] = OrderedDict()

    async def acquire(
        self, bucket: Bucket, tenant_id: str, subject: str, cost: int = 1
    ) -> RateLimitDecision:
        return self.try_acquire(bucket, tenant_id, subject, cost)

    def try_acquire(
        self, bucket: Bucket, tenant_id: str, subject: str, cost: int = 1
    ) -> RateLimitDecision:
        if cost < 1:
            raise ValueError("Cost must be at least one token")
        limits = self.limits[bucket]
        now = self.clock()
        scopes: tuple[tuple[Scope, tuple[str, ...], BucketPolicy], ...] = (
            ("principal", (bucket.value, tenant_id, subject), limits.principal),
            ("tenant", (bucket.value, tenant_id), limits.tenant),
        )
        views: list[tuple[Scope, tuple[str, ...], BucketPolicy, float]] = []
        for scope, key, policy in scopes:
            if cost > policy.capacity:
                return RateLimitDecision(
                    False, policy.capacity, 0, 0, None, bucket, scope, "cost_exceeds_capacity"
                )
            state = self._states.get(key)
            tokens = (
                policy.capacity
                if state is None
                else min(
                    float(policy.capacity),
                    state.tokens + (now - state.updated) * policy.refill_per_second,
                )
            )
            views.append((scope, key, policy, tokens))

        denied = next((view for view in views if view[3] < cost), None)
        if denied is not None:
            scope, _, policy, tokens = denied
            wait = math.ceil((cost - tokens) / policy.refill_per_second)
            return RateLimitDecision(
                False,
                policy.capacity,
                int(tokens),
                self._reset(policy, tokens),
                max(1, wait),
                bucket,
                scope,
                "rate_limited",
            )

        new_keys = sum(1 for _, key, _, _ in views if key not in self._states)
        if new_keys and not self._make_room(new_keys, now):
            policy = limits.principal
            return RateLimitDecision(
                False, policy.capacity, 0, 1, 1, bucket, "principal", "capacity_exhausted"
            )

        best: RateLimitDecision | None = None
        for scope, key, policy, tokens in views:
            remaining = tokens - cost
            self._states[key] = _State(remaining, now)
            self._states.move_to_end(key)
            candidate = RateLimitDecision(
                True,
                policy.capacity,
                int(remaining),
                self._reset(policy, remaining),
                None,
                bucket,
                scope,
            )
            if best is None or candidate.remaining < best.remaining:
                best = candidate
        assert best is not None
        return best

    @staticmethod
    def _reset(policy: BucketPolicy, tokens: float) -> int:
        return math.ceil((policy.capacity - tokens) / policy.refill_per_second)

    def _make_room(self, needed: int, now: float) -> bool:
        """Evict only fully refilled keys: they are indistinguishable from fresh ones, so
        eviction can never grant extra quota. Fail closed when no key is fully refilled.

        Scans from the idlest key and skips keys still spending, so one busy tenant at the
        front of the LRU order cannot block admission while idle keys behind it are full.
        The scan is bounded to ``_EVICTION_SCAN`` keys per call."""
        excess = len(self._states) + needed - self.capacity
        if excess <= 0:
            return True
        victims: list[tuple[str, ...]] = []
        for scanned, (key, state) in enumerate(self._states.items()):
            if scanned >= _EVICTION_SCAN:
                break
            policy = self._policy_for(key)
            refilled = state.tokens + (now - state.updated) * policy.refill_per_second
            if refilled >= policy.capacity:
                victims.append(key)
                if len(victims) == excess:
                    break
        if len(victims) < excess:
            return False
        for key in victims:
            del self._states[key]
        return True

    def _policy_for(self, key: tuple[str, ...]) -> BucketPolicy:
        limits = self.limits[Bucket(key[0])]
        return limits.principal if len(key) == 3 else limits.tenant
