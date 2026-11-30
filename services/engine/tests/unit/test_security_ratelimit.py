import pytest
from fastapi import HTTPException

from ledger_rag.security.ratelimit import (
    Bucket,
    BucketLimits,
    BucketPolicy,
    InMemoryRateLimiter,
    RateLimitDecision,
    RateLimiter,
)


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def make(
    principal: BucketPolicy,
    tenant: BucketPolicy,
    *,
    capacity: int = 100,
    clock: Clock | None = None,
) -> tuple[InMemoryRateLimiter, Clock]:
    clock = clock or Clock()
    limiter = InMemoryRateLimiter(
        {bucket: BucketLimits(principal, tenant) for bucket in Bucket},
        capacity=capacity,
        clock=clock,
    )
    return limiter, clock


async def test_burst_then_deny_with_standard_headers() -> None:
    limiter, _ = make(BucketPolicy(3, 1.0), BucketPolicy(100, 10.0))
    seen = [await limiter.acquire(Bucket.CHAT, "t", "u") for _ in range(3)]
    assert [d.allowed for d in seen] == [True, True, True]
    assert [d.remaining for d in seen] == [2, 1, 0]
    assert seen[0].headers() == {
        "X-RateLimit-Limit": "3",
        "X-RateLimit-Remaining": "2",
        "X-RateLimit-Reset": "1",
    }
    denied = await limiter.acquire(Bucket.CHAT, "t", "u")
    assert not denied.allowed
    assert denied.reason == "rate_limited"
    assert denied.scope == "principal"
    assert denied.headers() == {
        "X-RateLimit-Limit": "3",
        "X-RateLimit-Remaining": "0",
        "X-RateLimit-Reset": "3",
        "Retry-After": "1",
    }


async def test_refill_over_time_and_cap() -> None:
    limiter, clock = make(BucketPolicy(2, 0.5), BucketPolicy(100, 10.0))
    await limiter.acquire(Bucket.CHAT, "t", "u")
    await limiter.acquire(Bucket.CHAT, "t", "u")
    assert (await limiter.acquire(Bucket.CHAT, "t", "u")).retry_after_seconds == 2
    clock.now += 2
    assert (await limiter.acquire(Bucket.CHAT, "t", "u")).allowed
    clock.now += 10_000
    decision = await limiter.acquire(Bucket.CHAT, "t", "u")
    assert decision.remaining == 1  # capped at capacity, not accumulated


async def test_buckets_are_independent() -> None:
    limiter, _ = make(BucketPolicy(1, 0.1), BucketPolicy(10, 1.0))
    assert (await limiter.acquire(Bucket.CHAT, "t", "u")).allowed
    assert not (await limiter.acquire(Bucket.CHAT, "t", "u")).allowed
    assert (await limiter.acquire(Bucket.VOICE, "t", "u")).allowed
    assert (await limiter.acquire(Bucket.ADMIN, "t", "u")).allowed


async def test_tenant_ceiling_spans_principals_and_isolates_tenants() -> None:
    limiter, _ = make(BucketPolicy(10, 0.1), BucketPolicy(3, 0.1))
    for user in ("a", "b", "c"):
        assert (await limiter.acquire(Bucket.CHAT, "acme", user)).allowed
    denied = await limiter.acquire(Bucket.CHAT, "acme", "d")
    assert not denied.allowed
    assert denied.scope == "tenant"
    assert (await limiter.acquire(Bucket.CHAT, "globex", "a")).allowed


async def test_denial_spends_nothing_in_the_other_scope() -> None:
    limiter, _ = make(BucketPolicy(1, 0.1), BucketPolicy(5, 0.1))
    await limiter.acquire(Bucket.CHAT, "t", "u")
    for _ in range(10):
        assert not (await limiter.acquire(Bucket.CHAT, "t", "u")).allowed
    assert (await limiter.acquire(Bucket.CHAT, "t", "other")).allowed
    # Tenant bucket lost two tokens (u once, other once) despite ten denied attempts.
    assert limiter._states[("chat", "t")].tokens == pytest.approx(3, abs=0.01)


async def test_same_subject_in_different_tenants_does_not_collide() -> None:
    limiter, _ = make(BucketPolicy(1, 0.1), BucketPolicy(5, 0.1))
    assert (await limiter.acquire(Bucket.CHAT, "a", "u")).allowed
    assert (await limiter.acquire(Bucket.CHAT, "b", "u")).allowed


async def test_cost_weighting_and_validation() -> None:
    limiter, _ = make(BucketPolicy(5, 1.0), BucketPolicy(50, 1.0))
    assert (await limiter.acquire(Bucket.CHAT, "t", "u", cost=4)).remaining == 1
    denied = await limiter.acquire(Bucket.CHAT, "t", "u", cost=3)
    assert denied.retry_after_seconds == 2
    too_big = await limiter.acquire(Bucket.CHAT, "t", "u", cost=6)
    assert too_big.reason == "cost_exceeds_capacity"
    with pytest.raises(ValueError, match="at least one"):
        await limiter.acquire(Bucket.CHAT, "t", "u", cost=0)


async def test_capacity_evicts_only_refilled_keys_and_fails_closed() -> None:
    limiter, clock = make(BucketPolicy(1, 1.0), BucketPolicy(100, 100.0), capacity=4)
    assert (await limiter.acquire(Bucket.CHAT, "t", "a")).allowed  # 2 keys: a, tenant
    assert (await limiter.acquire(Bucket.CHAT, "t", "b")).allowed  # 3 keys
    full = await limiter.acquire(Bucket.CHAT, "t", "c")  # needs 1 more -> 4
    assert full.allowed
    blocked = await limiter.acquire(Bucket.CHAT, "t", "d")
    assert blocked.reason == "capacity_exhausted"
    with pytest.raises(HTTPException) as info:
        blocked.raise_if_denied()
    assert info.value.status_code == 503
    clock.now += 5
    assert (await limiter.acquire(Bucket.CHAT, "t", "d")).allowed


async def test_raise_if_denied_maps_to_429_with_headers() -> None:
    limiter, _ = make(BucketPolicy(1, 1.0), BucketPolicy(10, 1.0))
    (await limiter.acquire(Bucket.CHAT, "t", "u")).raise_if_denied()
    denied = await limiter.acquire(Bucket.CHAT, "t", "u")
    with pytest.raises(HTTPException) as info:
        denied.raise_if_denied()
    assert info.value.status_code == 429
    assert info.value.headers is not None
    assert info.value.headers["Retry-After"] == "1"
    assert "t" not in str(info.value.detail).split()


def test_default_limits_and_protocol() -> None:
    limiter = InMemoryRateLimiter()
    assert isinstance(limiter, RateLimiter)
    assert limiter.limits[Bucket.VOICE].principal.capacity == 30
    assert BucketPolicy.per_minute(60).refill_per_second == 1.0
    with pytest.raises(ValueError, match="positive"):
        BucketPolicy(0, 1.0)


def test_decision_without_retry_after_omits_header() -> None:
    decision = RateLimitDecision(True, 5, 4, 1, None, Bucket.CHAT, "tenant")
    assert "Retry-After" not in decision.headers()


async def test_busy_front_key_does_not_block_eviction_of_idle_full_keys() -> None:
    clock = Clock()
    limiter = InMemoryRateLimiter(
        {Bucket.CHAT: BucketLimits(BucketPolicy(1, 0.001), BucketPolicy(5, 100.0))},
        capacity=4,
        clock=clock,
    )
    assert (await limiter.acquire(Bucket.CHAT, "t1", "a")).allowed
    assert (await limiter.acquire(Bucket.CHAT, "t2", "b")).allowed
    clock.now += 1  # both tenant keys refill; the slow principal keys stay spent
    # The LRU front is a still-spending principal key, but idle full keys sit behind it.
    admitted = await limiter.acquire(Bucket.CHAT, "t3", "c")
    assert admitted.allowed
    assert len(limiter._states) <= 4


def test_limiter_capacity_must_hold_a_principal_and_tenant_key() -> None:
    for capacity in (-1, 0, 1):
        with pytest.raises(ValueError, match="at least 2"):
            InMemoryRateLimiter(capacity=capacity)
    InMemoryRateLimiter(capacity=2)


def test_per_minute_burst_validation() -> None:
    assert BucketPolicy.per_minute(60).capacity == 60
    assert BucketPolicy.per_minute(60, burst=5).capacity == 5
    with pytest.raises(ValueError, match="Burst"):
        BucketPolicy.per_minute(60, burst=0)
    with pytest.raises(ValueError, match="Burst"):
        BucketPolicy.per_minute(60, burst=-3)
