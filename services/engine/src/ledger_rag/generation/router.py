"""Failover LLM router: quota ledger, circuit breaker, deadline propagation, telemetry.

``RouterProvider`` fronts an ordered list of providers (primary first, e.g. Gemini's
OpenAI-compatible endpoint, then a Modal-hosted Qwen). A request moves to the next
provider only for failures that are about *capacity or health*:

- the provider's local quota ledger has no RPM/TPM/RPD headroom (``quota_exhausted``);
- its circuit breaker is open (``circuit_open``);
- it failed with a retryable error (transport, 408/425/5xx, 429);
- it used up its share of the request deadline (``timeout``). While a later provider is
  usable, part of the remaining time is reserved for it, so a hung primary cannot spend the
  whole deadline and leave the fallback unused.

Authentication, bad-request and invalid-response errors are never failed over: they
would repeat or hide a misconfiguration, and a different model must not silently mask
a validation failure. When every provider is skipped or fails, the router raises one
sanitized ``ProviderError``; it never returns degraded output. Events carry provider
names, reasons and counts only, never prompts, completions or credentials.

The ledger and breakers are in-process, matching the single-API-replica reference
deployment (see OPERATIONS.md); a multi-replica deployment needs a shared store.
"""

import asyncio
import json
import time
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import structlog

from ledger_rag.core.config import Settings
from ledger_rag.core.contracts import Provider
from ledger_rag.core.retry import MIN_ATTEMPT_SECONDS, retry_budget, time_remaining
from ledger_rag.generation.providers import ProviderError

log = structlog.get_logger(__name__)

MINUTE = 60.0
DAY = 86_400.0
CHARS_PER_TOKEN = 4
DEFAULT_OUTPUT_TOKENS = 1024
# Time kept for the next provider: at most this long and at most this share of what is left.
FALLBACK_RESERVE_SECONDS = 8.0
FALLBACK_RESERVE_SHARE = 0.4
# A provider that had at least this long and did not answer is unhealthy, not unlucky.
FAIR_ATTEMPT_SECONDS = 2.0

Dimension = Literal["rpm", "tpm", "rpd"]
BreakerState = Literal["closed", "open", "half_open"]
EventKind = Literal["success", "failure", "skipped", "failover", "exhausted", "rejected"]


class QuotaExceeded(RuntimeError):
    """A provider's local quota window is full; ``retry_after`` is seconds until room."""

    def __init__(self, dimension: Dimension, retry_after: float) -> None:
        super().__init__(f"{dimension} quota exhausted")
        self.dimension = dimension
        self.retry_after = retry_after


@dataclass(frozen=True)
class QuotaLimits:
    """Per-provider limits; ``0`` means unlimited for that dimension."""

    rpm: int = 0
    tpm: int = 0
    rpd: int = 0


@dataclass
class Reservation:
    """Tokens held against the TPM window until the call settles."""

    entry: list[float]  # [timestamp, tokens]
    day_stamp: float | None = None  # RPD window timestamp, when RPD is limited


class QuotaLedger:
    """Sliding-window request and token accounting (60 s for RPM/TPM, 24 h for RPD).

    ``reserve`` admits a request or raises ``QuotaExceeded``; it never blocks. Tokens
    are an estimate (provider responses here carry no usage), reserved up front and
    corrected by ``settle`` once the completion size is known.
    """

    def __init__(self, limits: QuotaLimits, *, clock: Callable[[], float] = time.monotonic) -> None:
        self.limits = limits
        self._clock = clock
        self._minute: deque[list[float]] = deque()
        self._day: deque[float] = deque()

    def _prune(self, now: float) -> None:
        while self._minute and now - self._minute[0][0] >= MINUTE:
            self._minute.popleft()
        while self._day and now - self._day[0] >= DAY:
            self._day.popleft()

    def usage(self) -> dict[Dimension, int]:
        self._prune(self._clock())
        return {
            "rpm": len(self._minute),
            "tpm": int(sum(entry[1] for entry in self._minute)),
            "rpd": len(self._day),
        }

    def reserve(self, tokens: int) -> Reservation:
        now = self._clock()
        self._prune(now)
        limits = self.limits
        if limits.rpd and len(self._day) >= limits.rpd:
            raise QuotaExceeded("rpd", DAY - (now - self._day[0]))
        if limits.rpm and len(self._minute) >= limits.rpm:
            raise QuotaExceeded("rpm", MINUTE - (now - self._minute[0][0]))
        if limits.tpm:
            used = sum(entry[1] for entry in self._minute)
            if used + tokens > limits.tpm:
                wait = self._tpm_wait(now, used + tokens - limits.tpm)
                raise QuotaExceeded("tpm", wait)
        entry = [now, float(tokens)]
        self._minute.append(entry)
        if limits.rpd:
            self._day.append(now)
        return Reservation(entry, now if limits.rpd else None)

    def _tpm_wait(self, now: float, excess: float) -> float:
        """Seconds until enough of the oldest tokens leave the window to free ``excess``."""
        freed = 0.0
        for stamp, tokens in self._minute:
            freed += tokens
            if freed >= excess:
                return max(0.0, MINUTE - (now - stamp))
        return MINUTE  # the request alone exceeds the whole window; wait for it to drain

    def settle(self, reservation: Reservation, tokens: int) -> None:
        """Replace the reserved estimate with ``tokens`` (the request still counts)."""
        reservation.entry[1] = float(tokens)

    def refund(self, reservation: Reservation) -> None:
        """Drop a reservation entirely: the call never consumed provider quota."""
        for index, entry in enumerate(self._minute):
            if entry is reservation.entry:
                del self._minute[index]
                break
        else:
            return  # already pruned out of the window; nothing was held
        if reservation.day_stamp is not None:
            try:
                self._day.remove(reservation.day_stamp)
            except ValueError:
                pass


@dataclass
class CircuitBreaker:
    """Open after ``threshold`` consecutive health failures; probe once after the reset.

    ``before`` raises when open, or when half-open with a probe already in flight, so
    exactly one request tests a recovering provider. Success closes the circuit; a
    failed probe re-opens it for another full window.
    """

    threshold: int
    reset_seconds: float
    clock: Callable[[], float] = time.monotonic
    _failures: int = field(default=0, init=False)
    _opened_at: float | None = field(default=None, init=False)
    _probing: bool = field(default=False, init=False)

    @property
    def state(self) -> BreakerState:
        if self._opened_at is None:
            return "closed"
        if self.clock() - self._opened_at >= self.reset_seconds:
            return "half_open"
        return "open"

    def allow(self) -> tuple[bool, bool]:
        """``(allowed, is_probe)``: admit a call (claiming the half-open probe slot).

        Only the holder of the probe (``is_probe``) may pass ``is_probe=True`` back to
        ``success``/``failure``/``release``; every other call must pass ``False`` so a
        concurrent cancellation can never free the slot and admit a second probe.
        """
        state = self.state
        if state == "open" or (state == "half_open" and self._probing):
            return False, False
        if state == "half_open":
            self._probing = True
            return True, True
        return True, False

    def success(self, *, is_probe: bool = False) -> None:
        self._failures = 0
        self._opened_at = None
        if is_probe:
            self._probing = False

    def release(self, *, is_probe: bool = False) -> None:
        """The call proved nothing about health (cancelled, or the caller's own error)."""
        if is_probe:
            self._probing = False

    def failure(self, *, is_probe: bool = False) -> None:
        if is_probe:
            self._probing = False
        self._failures += 1
        if self._opened_at is not None or self._failures >= self.threshold:
            self._opened_at = self.clock()


@dataclass(frozen=True)
class RouterEvent:
    """Structured telemetry; never contains prompt, completion or credential text."""

    kind: EventKind
    provider: str
    model: str = ""
    reason: str = ""
    latency_ms: float | None = None
    breaker: BreakerState = "closed"
    next_provider: str = ""


@dataclass
class Route:
    name: str
    provider: Provider
    ledger: QuotaLedger
    breaker: CircuitBreaker


class _RouteTimeout(ProviderError):
    pass


@dataclass(frozen=True)
class _Failure:
    reason: str
    kind: Literal["unavailable", "rate_limited"]


def estimate_tokens(
    messages: Sequence[dict[str, Any]], tools: Sequence[dict[str, Any]] | None
) -> int:
    size = len(json.dumps(messages, default=str)) + len(json.dumps(tools or [], default=str))
    return size // CHARS_PER_TOKEN + 1


def completion_tokens(result: dict[str, Any]) -> int:
    size = len(str(result.get("content") or "")) + len(
        json.dumps(result.get("tool_calls") or [], default=str)
    )
    return size // CHARS_PER_TOKEN + 1


class RouterProvider:
    """``Provider`` that fails over between ordered routes under the policy above."""

    def __init__(
        self,
        routes: Sequence[Route],
        *,
        max_output_tokens: int | None = None,
        fallback_reserve_seconds: float = FALLBACK_RESERVE_SECONDS,
        fair_attempt_seconds: float = FAIR_ATTEMPT_SECONDS,
        on_event: Callable[[RouterEvent], None] | None = None,
    ) -> None:
        if not routes:
            raise ValueError("A router needs at least one provider")
        if len({route.name for route in routes}) != len(routes):
            raise ValueError("Router provider names must be unique")
        self.routes = tuple(routes)
        self._output_tokens = max_output_tokens or DEFAULT_OUTPUT_TOKENS
        self._reserve = fallback_reserve_seconds
        self._fair = fair_attempt_seconds
        self._listeners: list[Callable[[RouterEvent], None]] = [on_event] if on_event else []

    @property
    def model(self) -> str:
        """The primary's model. Each completion names the model that answered it."""
        return self.routes[0].provider.model

    def subscribe(self, listener: Callable[[RouterEvent], None]) -> None:
        self._listeners.append(listener)

    def status(self) -> list[dict[str, Any]]:
        return [
            {
                "provider": route.name,
                "model": route.provider.model,
                "breaker": route.breaker.state,
                "usage": route.ledger.usage(),
            }
            for route in self.routes
        ]

    def _emit(self, event: RouterEvent) -> None:
        log.info(
            f"llm_router.{event.kind}",
            provider=event.provider,
            model=event.model,
            reason=event.reason,
            latency_ms=event.latency_ms,
            breaker=event.breaker,
            next_provider=event.next_provider,
        )
        for listener in self._listeners:
            try:
                listener(event)
            except Exception:  # telemetry must never break a request
                log.warning("llm_router.listener_failed", provider=event.provider)

    def _time_budget(self, position: int, remaining: float | None) -> float | None:
        """Seconds this route may use; None when no usable provider comes after it."""
        later = any(route.breaker.state != "open" for route in self.routes[position + 1 :])
        if remaining is None or not later:
            return None
        return remaining - min(self._reserve, remaining * FALLBACK_RESERVE_SHARE)

    async def _attempt(
        self,
        provider: Provider,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        temperature: float | None,
        budget: float | None,
    ) -> dict[str, Any]:
        """One route's completion; running out of ``budget`` is a retryable failure."""
        if budget is None:
            return await provider.complete(messages, tools, temperature=temperature)
        scope = asyncio.timeout(budget)
        try:
            # With another provider waiting, failing over beats retrying the same one.
            async with scope:
                with retry_budget(budget, 0):
                    return await provider.complete(messages, tools, temperature=temperature)
        except TimeoutError:
            if not scope.expired():
                raise
            raise _RouteTimeout("LLM provider timed out", kind="unavailable") from None

    async def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        *,
        temperature: float | None = None,
    ) -> dict[str, Any]:
        wanted = estimate_tokens(messages, tools) + self._output_tokens
        last: _Failure | None = None
        for position, route in enumerate(self.routes):
            remaining = time_remaining()
            if remaining is not None and remaining < MIN_ATTEMPT_SECONDS:
                if last is None:
                    raise TimeoutError("LLM deadline exhausted before any provider was tried")
                break  # too late to try another provider; report the failure we have
            admission = self._admit(route, wanted)
            if isinstance(admission, _Failure):
                last = admission
                self._emit(
                    RouterEvent(
                        "skipped",
                        route.name,
                        route.provider.model,
                        admission.reason,
                        breaker=route.breaker.state,
                        next_provider=self._next(position),
                    )
                )
                continue
            admitted, probe = admission
            started = time.monotonic()
            try:
                result = await self._attempt(
                    route.provider,
                    messages,
                    tools,
                    temperature,
                    self._time_budget(position, remaining),
                )
            except ProviderError as error:
                elapsed = time.monotonic() - started
                latency = round(elapsed * 1000, 1)
                reason = "timeout" if isinstance(error, _RouteTimeout) else error.kind
                if not error.retryable:
                    route.breaker.release(is_probe=probe)
                    route.ledger.refund(admitted)
                    self._emit(
                        RouterEvent(
                            "rejected",
                            route.name,
                            route.provider.model,
                            error.kind,
                            latency,
                            route.breaker.state,
                        )
                    )
                    raise
                if reason == "timeout" and elapsed < self._fair:
                    route.breaker.release(is_probe=probe)  # it never had a fair chance
                else:
                    route.breaker.failure(is_probe=probe)
                route.ledger.settle(admitted, 0)  # a failed call must not pin its estimate
                last = _Failure(
                    reason, "rate_limited" if error.kind == "rate_limited" else "unavailable"
                )
                self._emit(
                    RouterEvent(
                        "failure",
                        route.name,
                        route.provider.model,
                        reason,
                        latency,
                        route.breaker.state,
                        self._next(position),
                    )
                )
                continue
            except BaseException as error:
                left = time_remaining()
                elapsed = time.monotonic() - started
                if (
                    isinstance(error, asyncio.CancelledError)
                    and left is not None
                    and left <= 0.05
                    and elapsed >= self._fair
                ):  # The request deadline ran out while this provider was silent.
                    route.breaker.failure(is_probe=probe)
                    route.ledger.settle(admitted, 0)
                    self._emit(
                        RouterEvent(
                            "failure",
                            route.name,
                            route.provider.model,
                            "timeout",
                            round(elapsed * 1000, 1),
                            route.breaker.state,
                        )
                    )
                else:  # The client left, or a bug: says nothing about health.
                    route.breaker.release(is_probe=probe)
                    route.ledger.refund(admitted)
                raise
            route.breaker.success(is_probe=probe)
            route.ledger.settle(admitted, wanted - self._output_tokens + completion_tokens(result))
            latency = round((time.monotonic() - started) * 1000, 1)
            if last is not None:
                self._emit(
                    RouterEvent(
                        "failover",
                        route.name,
                        route.provider.model,
                        last.reason,
                        latency,
                        route.breaker.state,
                    )
                )
            self._emit(
                RouterEvent(
                    "success", route.name, route.provider.model, "", latency, route.breaker.state
                )
            )
            return {**result, "model": result.get("model") or route.provider.model}
        assert last is not None
        self._emit(RouterEvent("exhausted", "", reason=last.reason))
        raise ProviderError("All configured LLM providers are unavailable", kind=last.kind)

    def _admit(self, route: Route, wanted: int) -> tuple[Reservation, bool] | _Failure:
        """A quota reservation and probe flag, or why the route cannot take this request."""
        allowed, probe = route.breaker.allow()
        if not allowed:
            return _Failure("circuit_open", "unavailable")
        try:
            return route.ledger.reserve(wanted), probe
        except QuotaExceeded as exceeded:
            route.breaker.release(is_probe=probe)
            return _Failure(f"quota_exhausted:{exceeded.dimension}", "rate_limited")

    def _next(self, position: int) -> str:
        return self.routes[position + 1].name if position + 1 < len(self.routes) else ""

    async def close(self) -> None:
        results = await asyncio.gather(
            *(route.provider.close() for route in self.routes), return_exceptions=True
        )
        for result in results:
            if isinstance(result, BaseException):
                log.warning("llm_router.close_failed", error_class=type(result).__name__)


def make_router(settings: Settings, primary: Provider, fallback: Provider) -> RouterProvider:
    """Primary then fallback, with the quotas and breaker settings from ``Settings``."""

    def route(name: str, provider: Provider, limits: QuotaLimits) -> Route:
        return Route(
            name,
            provider,
            QuotaLedger(limits),
            CircuitBreaker(settings.llm_breaker_failures, settings.llm_breaker_reset_seconds),
        )

    return RouterProvider(
        [
            route(
                "primary",
                primary,
                QuotaLimits(
                    settings.llm_primary_rpm, settings.llm_primary_tpm, settings.llm_primary_rpd
                ),
            ),
            route(
                "fallback",
                fallback,
                QuotaLimits(
                    settings.llm_fallback_rpm, settings.llm_fallback_tpm, settings.llm_fallback_rpd
                ),
            ),
        ],
        max_output_tokens=settings.llm_max_tokens,
    )
