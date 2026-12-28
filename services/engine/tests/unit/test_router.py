"""LLM router: quota ledger, circuit breaker, failover policy, deadlines, telemetry."""

import asyncio
import json
from typing import Any

import httpx
import pytest
from pydantic import SecretStr, ValidationError

from ledger_rag.core.config import Settings
from ledger_rag.core.retry import request_deadline, retry_budget
from ledger_rag.generation.providers import (
    OpenAIProvider,
    ProviderError,
    make_provider,
)
from ledger_rag.generation.router import (
    CircuitBreaker,
    QuotaExceeded,
    QuotaLedger,
    QuotaLimits,
    Route,
    RouterEvent,
    RouterProvider,
)


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


class Fake:
    def __init__(self, model: str, *outcomes: object) -> None:
        self.model = model
        self.outcomes = list(outcomes)
        self.calls = 0
        self.temperatures: list[float | None] = []
        self.closed = False

    async def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        *,
        temperature: float | None = None,
    ) -> dict[str, Any]:
        self.calls += 1
        self.temperatures.append(temperature)
        outcome = (
            self.outcomes.pop(0) if self.outcomes else {"content": self.model, "tool_calls": []}
        )
        if isinstance(outcome, BaseException):
            raise outcome
        assert isinstance(outcome, dict)
        return outcome

    async def close(self) -> None:
        self.closed = True


MESSAGES = [{"role": "user", "content": "SECRET-PROMPT revenue?"}]


def route(name: str, provider: Fake, clock: Clock, limits: QuotaLimits | None = None,
          threshold: int = 2) -> Route:  # fmt: skip
    return Route(
        name,
        provider,
        QuotaLedger(limits or QuotaLimits(), clock=clock),
        CircuitBreaker(threshold, 30.0, clock=clock),
    )


def router(
    primary: Fake, fallback: Fake, clock: Clock, **kw: Any
) -> tuple[RouterProvider, list[RouterEvent]]:
    events: list[RouterEvent] = []
    result = RouterProvider(
        [
            route("primary", primary, clock, kw.get("primary_limits")),
            route("fallback", fallback, clock, kw.get("fallback_limits")),
        ],
        on_event=events.append,
        fair_attempt_seconds=kw.get("fair", 2.0),
    )
    return result, events


UNAVAILABLE = ProviderError("down", kind="unavailable", status=503)
LIMITED = ProviderError("429", kind="rate_limited", status=429)


def test_ledger_sliding_windows() -> None:
    clock = Clock()
    ledger = QuotaLedger(QuotaLimits(rpm=2, tpm=100, rpd=3), clock=clock)
    ledger.reserve(10)
    clock.now += 10
    ledger.reserve(10)
    with pytest.raises(QuotaExceeded) as rpm:
        ledger.reserve(10)
    assert rpm.value.dimension == "rpm" and rpm.value.retry_after == pytest.approx(50)
    clock.now += 50  # first request leaves the minute window
    ledger.reserve(10)  # third and last request of the day
    clock.now += 61
    with pytest.raises(QuotaExceeded) as rpd:
        ledger.reserve(10)
    assert rpd.value.dimension == "rpd"
    clock.now += 86_400
    assert ledger.usage() == {"rpm": 0, "tpm": 0, "rpd": 0}


def test_ledger_tpm_and_settle() -> None:
    clock = Clock()
    ledger = QuotaLedger(QuotaLimits(tpm=100), clock=clock)
    held = ledger.reserve(80)
    with pytest.raises(QuotaExceeded) as tpm:
        ledger.reserve(30)
    assert tpm.value.dimension == "tpm" and tpm.value.retry_after == pytest.approx(60)
    ledger.settle(held, 10)  # actual usage was far lower than the estimate
    ledger.reserve(30)
    assert ledger.usage()["tpm"] == 40
    with pytest.raises(QuotaExceeded) as huge:
        ledger.reserve(500)  # larger than the whole window
    assert huge.value.retry_after == 60


def test_ledger_unlimited_by_default() -> None:
    ledger = QuotaLedger(QuotaLimits())
    for _ in range(1000):
        ledger.reserve(10_000)


def test_breaker_half_open_single_probe() -> None:
    clock = Clock()
    breaker = CircuitBreaker(2, 30.0, clock=clock)
    assert breaker.allow() == (True, False)
    breaker.failure()
    assert breaker.state == "closed"
    breaker.failure()
    assert breaker.state == "open" and breaker.allow() == (False, False)
    clock.now += 30
    assert breaker.state == "half_open"
    assert breaker.allow() == (True, True) and breaker.allow() == (False, False)  # one probe
    breaker.failure(is_probe=True)  # failed probe re-opens for a full window
    assert breaker.state == "open"
    clock.now += 30
    assert breaker.allow() == (True, True)
    breaker.release(is_probe=True)  # cancelled probe: next caller may probe
    assert breaker.allow() == (True, True)
    breaker.success(is_probe=True)
    assert breaker.state == "closed" and breaker.allow() == (True, False)


def test_non_probe_release_cannot_free_the_probe_slot() -> None:
    clock = Clock()
    breaker = CircuitBreaker(1, 30.0, clock=clock)
    assert breaker.allow() == (True, False)  # admitted while closed: not a probe
    breaker.failure()
    assert breaker.state == "open"
    clock.now += 30
    assert breaker.allow() == (True, True)  # the one probe
    breaker.release()  # a concurrent non-probe call is cancelled
    assert breaker.allow() == (False, False)  # still exactly one probe in flight
    breaker.failure()  # a late non-probe failure does not free it either
    assert breaker.allow() == (False, False)
    breaker.release(is_probe=True)
    clock.now += 30
    assert breaker.allow() == (True, True)


def test_ledger_refund_removes_every_window_entry() -> None:
    clock = Clock()
    ledger = QuotaLedger(QuotaLimits(rpm=1, tpm=100, rpd=1), clock=clock)
    held = ledger.reserve(60)
    ledger.refund(held)
    assert ledger.usage() == {"rpm": 0, "tpm": 0, "rpd": 0}
    ledger.reserve(60)  # nothing left pinned: RPM and RPD admit again
    ledger.refund(held)  # refunding twice or after another reservation is a no-op
    assert ledger.usage() == {"rpm": 1, "tpm": 60, "rpd": 1}


async def test_primary_success_never_touches_fallback() -> None:
    primary, fallback = Fake("gemini"), Fake("qwen")
    provider, events = router(primary, fallback, Clock())
    assert (await provider.complete(MESSAGES))["content"] == "gemini"
    assert fallback.calls == 0
    assert [e.kind for e in events] == ["success"]


@pytest.mark.parametrize("error", [UNAVAILABLE, LIMITED])
async def test_retryable_errors_fail_over_and_report_served_model(error: ProviderError) -> None:
    primary, fallback = Fake("gemini", error), Fake("qwen")
    provider, events = router(primary, fallback, Clock())
    result = await provider.complete(MESSAGES)
    assert result["content"] == "qwen" and result["model"] == "qwen"
    assert [e.kind for e in events] == ["failure", "failover", "success"]
    assert events[0].next_provider == "fallback" and events[1].reason == error.kind


@pytest.mark.parametrize("kind", ["auth", "bad_request", "invalid_response"])
async def test_non_retryable_errors_never_fail_over(kind: str) -> None:
    error = ProviderError("nope", kind=kind)  # type: ignore[arg-type]
    primary, fallback = Fake("gemini", error), Fake("qwen")
    provider, events = router(primary, fallback, Clock())
    with pytest.raises(ProviderError) as raised:
        await provider.complete(MESSAGES)
    assert raised.value is error and fallback.calls == 0
    assert [e.kind for e in events] == ["rejected"]
    assert provider.routes[0].breaker.state == "closed"  # caller error is not ill health


async def test_unexpected_exceptions_propagate_without_failover() -> None:
    primary, fallback = Fake("gemini", ValueError("bug")), Fake("qwen")
    provider, _ = router(primary, fallback, Clock())
    with pytest.raises(ValueError, match="bug"):
        await provider.complete(MESSAGES)
    assert fallback.calls == 0


async def test_quota_exhaustion_skips_primary_without_calling_it() -> None:
    clock = Clock()
    primary, fallback = Fake("gemini"), Fake("qwen")
    provider, events = router(primary, fallback, clock, primary_limits=QuotaLimits(rpm=1))
    assert (await provider.complete(MESSAGES))["content"] == "gemini"
    assert (await provider.complete(MESSAGES))["content"] == "qwen"
    assert primary.calls == 1
    assert [e.kind for e in events][1:] == ["skipped", "failover", "success"]
    assert events[1].reason == "quota_exhausted:rpm"
    clock.now += 61  # window slides; the primary is preferred again
    assert (await provider.complete(MESSAGES))["content"] == "gemini"


async def test_tpm_estimate_blocks_large_requests() -> None:
    primary, fallback = Fake("gemini"), Fake("qwen")
    provider, events = router(primary, fallback, Clock(), primary_limits=QuotaLimits(tpm=500))
    await provider.complete(MESSAGES)  # 1024 default output estimate exceeds 500 TPM
    assert primary.calls == 0 and events[0].reason == "quota_exhausted:tpm"


async def test_circuit_opens_then_half_open_probe_recovers() -> None:
    clock = Clock()
    primary, fallback = Fake("gemini", UNAVAILABLE, UNAVAILABLE), Fake("qwen")
    provider, events = router(primary, fallback, clock)
    await provider.complete(MESSAGES)
    await provider.complete(MESSAGES)  # second failure opens the circuit (threshold 2)
    assert provider.routes[0].breaker.state == "open"
    await provider.complete(MESSAGES)
    assert primary.calls == 2  # open circuit: not called
    assert events[-3].reason == "circuit_open" and events[-3].kind == "skipped"
    clock.now += 31
    assert (await provider.complete(MESSAGES))["content"] == "gemini"  # probe succeeds
    assert provider.routes[0].breaker.state == "closed"


async def test_failed_probe_reopens_circuit() -> None:
    clock = Clock()
    primary = Fake("gemini", UNAVAILABLE, UNAVAILABLE, UNAVAILABLE)
    provider, _ = router(primary, Fake("qwen"), clock)
    for _ in range(2):
        await provider.complete(MESSAGES)
    clock.now += 31
    await provider.complete(MESSAGES)  # probe fails
    assert provider.routes[0].breaker.state == "open"
    await provider.complete(MESSAGES)
    assert primary.calls == 3


async def test_all_providers_failing_raises_one_sanitized_error() -> None:
    primary, fallback = Fake("gemini", UNAVAILABLE), Fake("qwen", LIMITED)
    provider, events = router(primary, fallback, Clock())
    with pytest.raises(ProviderError) as raised:
        await provider.complete(MESSAGES)
    assert raised.value.retryable and raised.value.kind == "rate_limited"
    assert "SECRET" not in str(raised.value) and events[-1].kind == "exhausted"


async def test_every_provider_skipped_raises_instead_of_degrading() -> None:
    limits = QuotaLimits(rpm=1)
    primary, fallback = Fake("gemini"), Fake("qwen")
    provider, _ = router(primary, fallback, Clock(), primary_limits=limits, fallback_limits=limits)
    await provider.complete(MESSAGES)
    await provider.complete(MESSAGES)
    with pytest.raises(ProviderError, match="All configured"):
        await provider.complete(MESSAGES)
    assert (primary.calls, fallback.calls) == (1, 1)


async def test_deadline_is_propagated() -> None:
    primary, fallback = Fake("gemini", UNAVAILABLE), Fake("qwen")
    provider, _ = router(primary, fallback, Clock())
    with retry_budget(0.1):  # less than the minimum useful attempt
        with pytest.raises(TimeoutError, match="deadline"):
            await provider.complete(MESSAGES)
    assert primary.calls == 0
    with retry_budget(0.3):  # enough time: failover to the fallback proceeds
        assert (await provider.complete(MESSAGES))["content"] == "qwen"


async def test_deadline_expiring_between_providers_reports_last_failure() -> None:
    class SlowFailure(Fake):
        async def complete(
            self, messages: Any, tools: Any = None, *, temperature: Any = None
        ) -> dict[str, Any]:
            await asyncio.sleep(0.2)
            raise UNAVAILABLE

    fallback = Fake("qwen")
    provider, _ = router(SlowFailure("gemini"), fallback, Clock())
    with retry_budget(0.4):
        with pytest.raises(ProviderError):
            await provider.complete(MESSAGES)
    assert fallback.calls == 0


async def test_cancellation_releases_probe_and_quota() -> None:
    clock = Clock()

    class Hang(Fake):
        async def complete(
            self, messages: Any, tools: Any = None, *, temperature: Any = None
        ) -> dict[str, Any]:
            await asyncio.sleep(10)
            return {}

    provider, _ = router(Hang("gemini"), Fake("qwen"), clock)
    route_ = provider.routes[0]
    for _ in range(2):
        route_.breaker.failure()
    clock.now += 31  # half-open
    task = asyncio.create_task(provider.complete(MESSAGES))
    await asyncio.sleep(0.01)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert route_.breaker.allow() == (True, True)  # probe slot was released
    assert route_.ledger.usage()["tpm"] == 0


@pytest.mark.parametrize("kind", ["bad_request", "auth"])
async def test_rejected_call_refunds_rpm_rpd_and_tpm(kind: str) -> None:
    clock = Clock()
    error = ProviderError("no", kind=kind, status=400)  # type: ignore[arg-type]
    provider, _ = router(
        Fake("gemini", error), Fake("qwen"), clock, primary_limits=QuotaLimits(1, 100_000, 1)
    )
    with pytest.raises(ProviderError):
        await provider.complete(MESSAGES)
    assert provider.routes[0].ledger.usage() == {"rpm": 0, "tpm": 0, "rpd": 0}
    assert (await provider.complete(MESSAGES))["content"] == "gemini"  # quota was not burned


async def test_cancelled_call_refunds_rpm_and_rpd() -> None:
    class Hang(Fake):
        async def complete(
            self, messages: Any, tools: Any = None, *, temperature: Any = None
        ) -> dict[str, Any]:
            await asyncio.sleep(10)
            return {}

    provider, _ = router(
        Hang("gemini"), Fake("qwen"), Clock(), primary_limits=QuotaLimits(1, 100_000, 1)
    )
    task = asyncio.create_task(provider.complete(MESSAGES))
    await asyncio.sleep(0.01)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert provider.routes[0].ledger.usage() == {"rpm": 0, "tpm": 0, "rpd": 0}


async def test_retryable_failure_does_not_pin_estimated_tokens() -> None:
    provider, _ = router(
        Fake("gemini", UNAVAILABLE), Fake("qwen"), Clock(),
        primary_limits=QuotaLimits(10, 100_000, 10),
    )  # fmt: skip
    await provider.complete(MESSAGES)  # fails over
    usage = provider.routes[0].ledger.usage()
    assert usage["tpm"] == 0 and usage["rpm"] == 1  # the attempt counts, its estimate does not


async def test_concurrent_cancellation_cannot_admit_a_second_probe() -> None:
    clock = Clock()

    class Hang(Fake):
        async def complete(
            self, messages: Any, tools: Any = None, *, temperature: Any = None
        ) -> dict[str, Any]:
            await asyncio.sleep(10)
            return {}

    provider, _ = router(Hang("gemini"), Fake("qwen"), clock)
    breaker = provider.routes[0].breaker
    assert breaker.allow() == (True, False)  # a non-probe call already in flight
    for _ in range(2):
        breaker.failure()
    clock.now += 31
    probe = asyncio.create_task(provider.complete(MESSAGES))
    await asyncio.sleep(0.01)
    breaker.release()  # the earlier non-probe call is cancelled
    assert breaker.allow() == (False, False)
    probe.cancel()
    with pytest.raises(asyncio.CancelledError):
        await probe
    assert breaker.allow() == (True, True)


async def test_every_completion_names_the_model_that_answered_it() -> None:
    primary, fallback = Fake("gemini", UNAVAILABLE), Fake("qwen")
    provider, _ = router(primary, fallback, Clock())
    # Graph nodes run in their own context, so the name must travel with the completion.
    first = await asyncio.create_task(provider.complete(MESSAGES))
    second = await asyncio.create_task(provider.complete(MESSAGES))
    assert (first["model"], second["model"]) == ("qwen", "gemini")
    assert provider.model == "gemini"  # static: never the leftovers of another request


class Hang(Fake):
    async def complete(
        self, messages: Any, tools: Any = None, *, temperature: Any = None
    ) -> dict[str, Any]:
        self.calls += 1
        await asyncio.sleep(30)
        return {}


async def test_hung_primary_leaves_time_for_the_fallback() -> None:
    primary, fallback = Hang("gemini"), Fake("qwen")
    provider, events = router(primary, fallback, Clock(), fair=0.05)
    for _ in range(2):
        async with request_deadline(0.8):
            assert (await provider.complete(MESSAGES))["model"] == "qwen"
    assert [(e.kind, e.reason) for e in events[:2]] == [
        ("failure", "timeout"),
        ("failover", "timeout"),
    ]
    assert provider.routes[0].breaker.state == "open"  # two timeouts: stop paying for them
    async with request_deadline(0.8):
        await provider.complete(MESSAGES)
    assert primary.calls == 2


async def test_client_timeout_fails_over_instead_of_retrying_the_primary() -> None:
    attempts: list[str] = []

    def slow(request: httpx.Request) -> httpx.Response:
        attempts.append(request.url.host)
        raise httpx.ReadTimeout("slow", request=request)

    primary = OpenAIProvider(llm_settings())  # default policy: two retries
    await primary._client.aclose()
    primary._client = httpx.AsyncClient(transport=httpx.MockTransport(slow))
    provider, _ = router(primary, Fake("qwen"), Clock())  # type: ignore[arg-type]
    async with request_deadline(5):
        assert (await provider.complete(MESSAGES))["model"] == "qwen"
    assert attempts == ["primary.test"]
    await provider.close()


async def test_deadline_on_the_last_provider_counts_against_its_health() -> None:
    provider, events = router(Fake("gemini", UNAVAILABLE), Hang("qwen"), Clock(), fair=0.05)
    with pytest.raises(TimeoutError):
        async with request_deadline(0.4):
            await provider.complete(MESSAGES)
    assert events[-1].provider == "fallback" and events[-1].reason == "timeout"
    assert provider.routes[1].breaker._failures == 1


async def test_short_attempts_do_not_open_the_breaker() -> None:
    provider, _ = router(Hang("gemini"), Fake("qwen"), Clock())  # fair attempt: 2 s
    async with request_deadline(0.8):
        await provider.complete(MESSAGES)
    assert provider.routes[0].breaker._failures == 0


async def test_telemetry_has_no_content_and_listener_errors_are_isolated() -> None:
    primary, fallback = Fake("gemini", UNAVAILABLE), Fake("qwen")
    provider, events = router(primary, fallback, Clock())

    def broken(event: RouterEvent) -> None:
        raise RuntimeError("listener bug")

    provider.subscribe(broken)
    await provider.complete(MESSAGES)
    assert "SECRET" not in repr(events)
    status = provider.status()
    assert [s["provider"] for s in status] == ["primary", "fallback"]
    assert status[0]["usage"]["rpm"] == 1


async def test_close_closes_every_provider() -> None:
    primary, fallback = Fake("a"), Fake("b")
    provider, _ = router(primary, fallback, Clock())
    await provider.close()
    assert primary.closed and fallback.closed


def test_router_validation() -> None:
    with pytest.raises(ValueError, match="at least one"):
        RouterProvider([])
    clock = Clock()
    same = [route("x", Fake("a"), clock), route("x", Fake("b"), clock)]
    with pytest.raises(ValueError, match="unique"):
        RouterProvider(same)


def llm_settings(**extra: Any) -> Settings:
    return Settings(
        demo_token=SecretStr("demo-test-token"),
        provider="openai",
        llm_model="gemini-flash",
        llm_api_key=SecretStr("primary-secret"),
        llm_base_url="https://primary.test/v1",
        **extra,
    )


def test_production_fallback_https_check_is_case_insensitive() -> None:
    from ledger_rag.core.config import validate_service_url

    with pytest.raises(ValueError, match="HTTPS"):
        validate_service_url("HTTP://f.test/v1", https=True)
    validate_service_url("HTTPS://f.test/v1", https=True)
    fields: dict[str, Any] = {
        "llm_fallback_provider": "openai",
        "llm_fallback_model": "qwen",
        "llm_fallback_base_url": "HTTP://f.test/v1",
    }
    llm_settings(**fields)  # outside production a plain-HTTP fallback is allowed
    with pytest.raises(ValidationError, match="HTTPS"):
        llm_settings(environment="production", **fields)


def test_settings_validate_fallback() -> None:
    with pytest.raises(ValidationError):
        llm_settings(llm_fallback_provider="openai")  # missing url and model
    with pytest.raises(ValidationError):
        Settings(
            demo_token=SecretStr("demo-test-token"),
            llm_fallback_provider="openai",
            llm_fallback_base_url="https://f.test/v1",
            llm_fallback_model="qwen",
        )  # extractive primary
    with pytest.raises(ValidationError):
        llm_settings(
            llm_fallback_provider="openai",
            llm_fallback_base_url="https://f.test/v1",
            llm_fallback_model="qwen",
            llm_fallback_extra_body={"model": "x"},
        )
    with pytest.raises(ValidationError):
        llm_settings(llm_primary_rpm=-1)


async def test_factory_wires_router_with_distinct_endpoints_and_quotas() -> None:
    settings = llm_settings(
        llm_fallback_provider="openai",
        llm_fallback_base_url="https://qwen.test/v1",
        llm_fallback_api_key=SecretStr("fallback-secret"),
        llm_fallback_model="qwen-27b",
        llm_primary_rpm=15,
        llm_primary_rpd=1500,
        llm_fallback_tpm=50_000,
        llm_breaker_failures=3,
        llm_max_tokens=256,
    )
    provider = make_provider(settings)
    assert isinstance(provider, RouterProvider)
    primary, fallback = (r.provider for r in provider.routes)
    assert isinstance(primary, OpenAIProvider) and isinstance(fallback, OpenAIProvider)
    assert (primary.model, fallback.model) == ("gemini-flash", "qwen-27b")
    assert provider.routes[0].ledger.limits == QuotaLimits(rpm=15, rpd=1500)
    assert provider.routes[1].ledger.limits == QuotaLimits(tpm=50_000)
    assert provider.routes[0].breaker.threshold == 3

    seen: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.url.host == "primary.test":
            return httpx.Response(503, json={})
        body = {"choices": [{"message": {"content": "from qwen"}}]}
        return httpx.Response(200, json=body)

    for inner in (primary, fallback):
        await inner._client.aclose()  # type: ignore[attr-defined]
        inner._client = httpx.AsyncClient(transport=httpx.MockTransport(handle))  # type: ignore[attr-defined]
        inner._retry = type(inner._retry)(0, 0.01, 0.01)  # type: ignore[attr-defined]
    result = await provider.complete(MESSAGES)
    assert result["content"] == "from qwen" and result["model"] == "qwen-27b"
    assert [r.url.host for r in seen] == ["primary.test", "qwen.test"]
    assert seen[0].headers["authorization"] == "Bearer primary-secret"
    assert seen[1].headers["authorization"] == "Bearer fallback-secret"
    assert json.loads(seen[1].content)["model"] == "qwen-27b"
    await provider.close()


async def test_http_status_classification_drives_failover() -> None:
    async def run(status: int) -> ProviderError:
        provider = OpenAIProvider(llm_settings())
        await provider._client.aclose()
        provider._client = httpx.AsyncClient(
            transport=httpx.MockTransport(lambda r: httpx.Response(status, json={}))
        )
        provider._retry = type(provider._retry)(0, 0.01, 0.01)
        with pytest.raises(ProviderError) as raised:
            await provider.complete(MESSAGES)
        await provider.close()
        return raised.value

    assert [
        (e.kind, e.retryable) for e in [await run(s) for s in (429, 503, 401, 403, 400, 404)]
    ] == [
        ("rate_limited", True),
        ("unavailable", True),
        ("auth", False),
        ("auth", False),
        ("bad_request", False),
        ("bad_request", False),
    ]


async def test_transport_failure_is_retryable() -> None:
    provider = OpenAIProvider(llm_settings())
    await provider._client.aclose()

    def boom(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    provider._client = httpx.AsyncClient(transport=httpx.MockTransport(boom))
    provider._retry = type(provider._retry)(0, 0.01, 0.01)
    with pytest.raises(ProviderError) as raised:
        await provider.complete(MESSAGES)
    assert raised.value.kind == "unavailable" and raised.value.retryable
    await provider.close()


def test_no_fallback_returns_plain_provider() -> None:
    assert isinstance(make_provider(llm_settings()), OpenAIProvider)


async def test_the_temperature_of_a_call_reaches_the_primary_and_the_fallback() -> None:
    primary = Fake("primary", ProviderError("down", kind="unavailable"))
    fallback = Fake("fallback")
    routed, _ = router(primary, fallback, Clock())
    await routed.complete(MESSAGES, temperature=0.7)
    assert primary.temperatures == fallback.temperatures == [0.7]
