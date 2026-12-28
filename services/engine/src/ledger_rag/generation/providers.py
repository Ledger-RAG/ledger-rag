"""Small HTTP adapters with an OpenAI-normalized tool contract.

Transient failures (429/5xx overload, transport errors) are retried within the
request deadline by ``core.retry``; other statuses fail fast and sanitized.

``complete`` returns ``content`` and ``tool_calls``, plus ``truncated: True`` when the reply
hit a token limit or was aborted: callers must never present such text as a complete answer.
A reply the model ended itself with nothing in it is an empty answer (the model has none),
not an error.
"""

import json
import re
from typing import Any, Literal

import httpx

from ledger_rag.core.config import Settings
from ledger_rag.core.contracts import Provider
from ledger_rag.core.retry import RETRYABLE_STATUS, RetryPolicy, send_with_retries
from ledger_rag.generation.program import extract_numbers
from ledger_rag.generation.reasoning import SPECIAL_TOKENS, message_reasoning, split_reasoning
from ledger_rag.generation.scale import annotate
from ledger_rag.generation.tool_protocol import as_text, new_call, parse_calls

# native: the server's own tool calling. prompted: tools described and called as text, for
# servers or models without it. off: tools are never offered.
ToolMode = Literal["native", "prompted", "off"]
# Replies that ended normally. Any other stated reason ("length", "max_tokens", "abort", ...)
# means the text may stop anywhere, so an unknown one counts as cut off.
_FINISHED = frozenset(
    "stop tool_calls function_call end_turn tool_use stop_sequence eos eos_token".split()
)
_WITHHELD = frozenset({"content_filter", "refusal"})


_REASONING_ONLY = (
    "LLM returned reasoning without an answer; raise LEDGER_LLM_MAX_TOKENS "
    "or disable thinking via LEDGER_LLM_EXTRA_BODY"
)


class _ReasoningOnly(ValueError):
    pass


class ProviderError(RuntimeError):
    """A sanitized upstream transport or protocol failure.

    ``kind`` drives failover (``generation.router``): only ``unavailable`` (transport,
    408/425/5xx) and ``rate_limited`` (429) may be retried on another provider.
    ``auth``, ``bad_request`` and ``invalid_response`` never are: they would repeat
    on the same request or hide a misconfiguration.
    """

    RETRYABLE = frozenset({"unavailable", "rate_limited"})

    def __init__(
        self,
        message: str,
        *,
        kind: Literal[
            "unavailable", "rate_limited", "auth", "bad_request", "invalid_response"
        ] = "invalid_response",
        status: int | None = None,
    ) -> None:
        super().__init__(message)
        self.kind = kind
        self.status = status

    @property
    def retryable(self) -> bool:
        return self.kind in self.RETRYABLE


def _status_kind(status: int) -> Literal["unavailable", "rate_limited", "auth", "bad_request"]:
    if status == 429:
        return "rate_limited"
    if status in RETRYABLE_STATUS or status >= 500:
        return "unavailable"
    if status in {401, 403}:
        return "auth"
    return "bad_request"


def _endpoint(base: str, suffix: str) -> str:
    base = base.rstrip("/")
    return base if base.endswith("/" + suffix) else base + "/" + suffix


def _arguments(value: Any) -> dict[str, Any]:
    if isinstance(value, str):
        value = json.loads(value)
    if not isinstance(value, dict):
        raise ValueError("Tool arguments must be an object")
    return value


def _call(value: dict[str, Any]) -> dict[str, Any]:
    """A call from our own history, which must already be well formed."""
    function = value.get("function", value)
    if not isinstance(function, dict):
        raise ValueError("Invalid function")
    call_id, name = value.get("id"), function.get("name")
    if not isinstance(call_id, str) or not call_id:
        raise ValueError("Missing tool id")
    if not isinstance(name, str) or not name:
        raise ValueError("Missing tool name")
    return {"id": call_id, "name": name, "arguments": _arguments(function.get("arguments"))}


def _new_calls(values: list[Any]) -> list[dict[str, Any]]:
    """Calls from a response: ids are made unique and bad arguments stay correctable."""
    calls: list[dict[str, Any]] = []
    seen: set[str] = set()
    for value in values:
        if not isinstance(value, dict):
            raise ValueError("Invalid tool call")
        function = value.get("function", value)
        if not isinstance(function, dict):
            raise ValueError("Invalid function")
        call = new_call(function.get("name"), function.get("arguments"), value.get("id"))
        if call["id"] in seen:
            call = {**call, "id": new_call(None, None)["id"]}
        seen.add(call["id"])
        calls.append(call)
    return calls


def _cut_off(reason: Any) -> bool:
    return reason is not None and reason not in _FINISHED | _WITHHELD


def _completion(content: str, calls: list[dict[str, Any]], reason: Any) -> dict[str, Any]:
    if reason in _WITHHELD:
        content, calls = "", []
    result: dict[str, Any] = {"content": content, "tool_calls": calls}
    if _cut_off(reason):
        result["truncated"] = True
    return result


def _merge_user_turns(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Strict chat templates (Mistral, Gemma) reject two user messages in a row."""
    merged: list[dict[str, Any]] = []
    for message in messages:
        if merged and message.get("role") == "user" == merged[-1].get("role"):
            merged[-1] = {
                **merged[-1],
                "content": f"{merged[-1]['content']}\n\n{message['content']}",
            }
        else:
            merged.append(message)
    return merged


def _years(text: str) -> set[str]:
    return set(re.findall(r"\b(?:FY\s*)?((?:19|20)\d{2})\b", text, flags=re.IGNORECASE))


def _single_period(question: str) -> str | None:
    years = _years(question)
    if len(years) != 1 or re.search(
        r"\b(?:compar\w*|versus|vs|between|before|after|since|through|until|"
        r"trend\w*|growth|chang\w*|previous|prior)\b|"
        r"\bas\s+of\b|\byear[\s-]+over[\s-]+year\b|\blast\s+year\b",
        question,
        flags=re.IGNORECASE,
    ):
        return None
    return next(iter(years))


class ExtractiveProvider:
    """Lexical demo, not semantic reasoning.

    Single explicit-year questions require that year in a quoted sentence,
    or an unambiguous document-title year for sentences without explicit years.
    Comparative sentences retain their complete period/value attribution.
    Publication dates never establish the financial reporting period.
    Comparisons and temporal ranges retain the ordinary lexical selection.
    """

    model = "extractive-demo"

    async def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        *,
        temperature: float | None = None,
    ) -> dict[str, Any]:
        del tools, temperature
        content = ""
        for message in reversed(messages):
            if message.get("role") != "user":
                continue
            try:
                data = json.loads(message.get("content", ""))
            except (ValueError, TypeError):
                break
            if not isinstance(data, dict):
                break
            question = str(data.get("question", ""))
            requested_year = _single_period(question)
            question_years = _years(question)
            words = {
                word
                for word in re.findall(r"\w+", question.lower())
                if len(word) > 2
                and word not in question_years
                and not re.fullmatch(r"fy(?:19|20)\d{2}", word)
                and word
                not in {
                    "the",
                    "and",
                    "was",
                    "were",
                    "what",
                    "which",
                    "how",
                    "for",
                    "with",
                    "does",
                    "did",
                    "are",
                    "that",
                    "from",
                    "this",
                    "about",
                    "fiscal",
                    "year",
                }
            }
            candidates: list[tuple[int, str]] = []
            evidence = data.get("evidence", [])
            if not isinstance(evidence, list):
                break
            for item in evidence:
                if not isinstance(item, dict):
                    continue
                marker, text = item.get("id"), item.get("text")
                if not isinstance(marker, str) or not re.fullmatch(r"C[1-9]\d*", marker):
                    continue
                if not isinstance(text, str):
                    continue
                title = item.get("title", "")
                title = title if isinstance(title, str) else ""
                title_years = _years(title)
                numbers = annotate(text, extract_numbers(text), title)
                position = 0
                for sentence in re.split(r"(?<=[.!?])\s+|\n+", text):
                    start = text.index(sentence, position)
                    position = start + len(sentence)
                    if requested_year:
                        sentence_years = _years(sentence)
                        if sentence_years:
                            if requested_year not in sentence_years:
                                continue
                        elif title_years != {requested_year}:
                            continue
                    overlap = len(words & set(re.findall(r"\w+", sentence.lower())))
                    if overlap and sentence.strip():
                        # A table row quoted without its caption would be off by the scale.
                        scales = {
                            number.inherited
                            for number in numbers
                            if number.cell
                            and number.basis == "stated"
                            and start <= number.core_start < position
                        }
                        note = f" (in {scales.pop()}s)" if len(scales) == 1 else ""
                        candidates.append((overlap, f"{sentence.strip()}{note} [{marker}]"))
            candidates.sort(key=lambda item: item[0], reverse=True)
            count = 1 if data.get("profile") == "voice" else 3
            content = "\n\n".join(dict.fromkeys(item[1] for item in candidates[:count]))
            break
        return {"content": content, "tool_calls": []}

    async def close(self) -> None:
        return None


class _HTTPProvider:
    def __init__(self, settings: Settings) -> None:
        self.model = settings.llm_model
        self._base_url = settings.llm_base_url
        self._key = settings.llm_api_key.get_secret_value() if settings.llm_api_key else ""
        self._temperature = settings.llm_temperature
        self._max_tokens = settings.llm_max_tokens
        self._retry = RetryPolicy.from_settings(settings)
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(settings.llm_timeout_seconds, connect=5.0),
            follow_redirects=False,
        )

    async def _post(
        self, suffix: str, body: dict[str, Any], headers: dict[str, str], hint: str = ""
    ) -> Any:
        try:
            # A lone surrogate (a cut emoji in model output) must not fail the whole request.
            payload = json.dumps(body, ensure_ascii=False, allow_nan=False)
            request = self._client.build_request(
                "POST",
                _endpoint(self._base_url, suffix),
                content=payload.encode("utf-8", "replace"),
                headers={"Content-Type": "application/json", **headers},
            )
            response = await send_with_retries(
                lambda: self._client.send(request), self._retry, operation="llm"
            )
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            kind = _status_kind(status)
            raise ProviderError(
                f"LLM endpoint returned HTTP {status}" + (hint if kind == "bad_request" else ""),
                kind=kind,
                status=status,
            ) from None
        except httpx.HTTPError:
            raise ProviderError("LLM endpoint transport failure", kind="unavailable") from None
        try:
            return response.json()
        except ValueError:
            raise ProviderError("LLM endpoint returned invalid JSON") from None

    async def close(self) -> None:
        await self._client.aclose()


class OpenAIProvider(_HTTPProvider):
    def __init__(self, settings: Settings, *, tool_mode: ToolMode = "native") -> None:
        super().__init__(settings)
        self._tool_mode = tool_mode
        # Only explicitly configured controls are sent; compatible servers differ on
        # which they accept (e.g. newer OpenAI models need max_completion_tokens).
        self._generation: dict[str, Any] = {
            key: value
            for key, value in {
                "temperature": settings.llm_temperature,
                settings.llm_max_tokens_parameter: settings.llm_max_tokens,
                "seed": settings.llm_seed,
                "reasoning_effort": settings.llm_reasoning_effort,
            }.items()
            if value is not None
        }
        self._extra_body = dict(settings.llm_extra_body)

    async def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        *,
        temperature: float | None = None,
    ) -> dict[str, Any]:
        if self._tool_mode == "off":
            tools = None
        try:
            if self._tool_mode == "native":
                wire_messages = [self._wire(message) for message in messages]
            else:
                wire_messages = as_text(messages, tools)
            wire_messages = _merge_user_turns(wire_messages)
        except (ValueError, TypeError, KeyError, AttributeError):
            raise ProviderError("Invalid tool-call history") from None
        body: dict[str, Any] = {
            **self._extra_body,
            "model": self.model,
            "messages": wire_messages,
            **self._generation,
        }
        if temperature is not None:
            body["temperature"] = temperature
            if temperature > 0:
                body.pop("seed", None)  # One fixed seed would make every sample the same.
        hint = ""
        if tools and self._tool_mode == "native":
            body["tools"] = tools
            hint = (
                " for a request with tools; if the server has no tool calling, set "
                "LEDGER_LLM_TOOL_MODE=prompted"
            )
        # Keyless local servers get no header at all; some reject an empty bearer token.
        headers = {"Authorization": f"Bearer {self._key}"} if self._key else {}
        data = await self._post("chat/completions", body, headers, hint)
        try:
            return self._read(data["choices"], [tool["function"]["name"] for tool in tools or []])
        except _ReasoningOnly:
            raise ProviderError(_REASONING_ONLY) from None
        except (ValueError, TypeError, KeyError, AttributeError, IndexError):
            raise ProviderError("Invalid OpenAI completion response") from None

    @staticmethod
    def _wire(message: dict[str, Any]) -> dict[str, Any]:
        if "tool_calls" not in message:
            return dict(message)
        return {
            **message,
            "tool_calls": [
                {
                    "id": call["id"],
                    "type": "function",
                    "function": {
                        "name": call["name"],
                        "arguments": json.dumps(call["arguments"], ensure_ascii=False),
                    },
                }
                for call in (_call(value) for value in message["tool_calls"])
            ],
        }

    @staticmethod
    def _read(choices: Any, offered: list[str]) -> dict[str, Any]:
        if not isinstance(choices, list) or not choices:
            raise ValueError("Missing choices")
        reason = choices[0].get("finish_reason")
        message = choices[0]["message"]
        content = message.get("content")
        native = message.get("tool_calls") or []
        if not isinstance(native, list):
            raise ValueError("Invalid tool calls")
        calls = _new_calls(native)
        # Reasoning servers return thinking separately; it is never surfaced, and
        # thinking leaked into content (no server parser, truncation) is removed.
        reasoning = message_reasoning(message)
        if content is None and (calls or (reason is not None and not _cut_off(reason))):
            content = ""  # The model ended its turn without text: it has no answer.
        if isinstance(content, str):
            answer, leaked = split_reasoning(content)
            reasoning = reasoning or leaked
            if offered and not calls:
                answer, calls = parse_calls(answer, offered)
            answer = SPECIAL_TOKENS.sub("", answer)
            content = answer.strip() if answer != content else content
        if reasoning and not (content or "").strip() and not calls:
            if reason is None or _cut_off(reason):
                raise _ReasoningOnly
        if not isinstance(content, str):
            raise ValueError("Invalid content")
        return _completion(content, calls, reason)


class AnthropicProvider(_HTTPProvider):
    DEFAULT_MAX_TOKENS = 2048

    def __init__(self, settings: Settings) -> None:
        # Fail at startup rather than silently ignoring controls Messages lacks.
        if settings.llm_seed is not None or settings.llm_reasoning_effort is not None:
            raise ProviderError("Anthropic does not support llm_seed or llm_reasoning_effort")
        if settings.llm_extra_body:
            raise ProviderError("llm_extra_body applies only to OpenAI-compatible providers")
        if settings.llm_temperature is not None and settings.llm_temperature > 1:
            raise ProviderError("Anthropic llm_temperature must be between 0 and 1")
        super().__init__(settings)

    async def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        *,
        temperature: float | None = None,
    ) -> dict[str, Any]:
        system: list[str] = []
        wire_messages: list[dict[str, Any]] = []
        used: set[str] = set()
        try:
            for message in messages:
                role = message["role"]
                content = message.get("content") or ""
                if not isinstance(content, str):
                    raise ValueError("Text history required")
                if role == "system":
                    system.append(content)
                    continue
                blocks: list[dict[str, Any]] = []
                if role == "tool":
                    role = "user"
                    blocks.append(
                        {
                            "type": "tool_result",
                            "tool_use_id": message["tool_call_id"],
                            "content": content,
                        }
                    )
                elif role in {"assistant", "user"}:
                    if content:
                        blocks.append({"type": "text", "text": content})
                    for value in message.get("tool_calls", []):
                        call = _call(value)
                        used.add(call["name"])
                        blocks.append(
                            {
                                "type": "tool_use",
                                "id": call["id"],
                                "name": call["name"],
                                "input": call["arguments"],
                            }
                        )
                else:
                    raise ValueError("Invalid role")
                if wire_messages and wire_messages[-1]["role"] == role:
                    wire_messages[-1]["content"].extend(blocks)
                else:
                    wire_messages.append({"role": role, "content": blocks})
            body: dict[str, Any] = {
                "model": self.model,
                "max_tokens": self._max_tokens or self.DEFAULT_MAX_TOKENS,
                "messages": wire_messages,
            }
            if temperature is None:
                temperature = self._temperature
            if temperature is not None:
                body["temperature"] = temperature
            if system:
                body["system"] = "\n\n".join(system)
            if tools:
                body["tools"] = [
                    {
                        "name": tool["function"]["name"],
                        "description": tool["function"].get("description", ""),
                        "input_schema": tool["function"]["parameters"],
                    }
                    for tool in tools
                ]
            elif used:
                # Messages rejects tool history without definitions; none may be called.
                body["tools"] = [
                    {"name": name, "input_schema": {"type": "object"}} for name in sorted(used)
                ]
                body["tool_choice"] = {"type": "none"}
        except (ValueError, TypeError, KeyError, AttributeError):
            raise ProviderError("Invalid Anthropic tool or message history") from None
        headers = {"anthropic-version": "2023-06-01"}
        if self._key:
            headers |= {"x-api-key": self._key, "Authorization": f"Bearer {self._key}"}
        data = await self._post("messages", body, headers)
        try:
            blocks, reason = data["content"], data.get("stop_reason")
            if not isinstance(blocks, list) or (not blocks and reason is None):
                raise ValueError("Missing content")
            texts: list[str] = []
            found: list[dict[str, Any]] = []
            for block in blocks:
                if block["type"] == "text":
                    if not isinstance(block["text"], str):
                        raise ValueError("Invalid text")
                    texts.append(block["text"])
                elif block["type"] == "tool_use":
                    found.append(
                        {"id": block["id"], "name": block["name"], "arguments": block["input"]}
                    )
                elif block["type"] not in {"thinking", "redacted_thinking"}:
                    raise ValueError("Unknown content block")
            if not texts and not found:
                if _cut_off(reason):
                    raise _ReasoningOnly
                if reason is None:
                    raise ValueError("No completion")
            answer, _ = split_reasoning("\n".join(texts))
            return _completion(answer, _new_calls(found), reason)
        except _ReasoningOnly:
            raise ProviderError(_REASONING_ONLY) from None
        except (ValueError, TypeError, KeyError, AttributeError):
            raise ProviderError("Invalid Anthropic completion response") from None


def _single_provider(settings: Settings, kind: str, tool_mode: ToolMode) -> Provider:
    if kind == "extractive":
        return ExtractiveProvider()
    if kind == "openai":
        return OpenAIProvider(settings, tool_mode=tool_mode)
    return AnthropicProvider(settings)


def fallback_settings(settings: Settings) -> Settings:
    """Settings whose ``llm_*`` endpoint fields describe the failover provider.

    The primary's generation controls (temperature, seed, reasoning effort) carry over
    except for Anthropic, which cannot accept seed or reasoning effort.
    """
    update: dict[str, Any] = {
        "provider": settings.llm_fallback_provider,
        "llm_base_url": settings.llm_fallback_base_url,
        "llm_api_key": settings.llm_fallback_api_key,
        "llm_model": settings.llm_fallback_model,
        "llm_extra_body": dict(settings.llm_fallback_extra_body),
    }
    if settings.llm_fallback_provider == "anthropic":
        update.update(llm_seed=None, llm_reasoning_effort=None)
    return settings.model_copy(update=update)


def make_provider(settings: Settings) -> Provider:
    primary = _single_provider(settings, settings.provider, settings.llm_tool_mode)
    if not settings.llm_fallback_provider:
        return primary
    from ledger_rag.generation.router import make_router

    fallback = _single_provider(
        fallback_settings(settings),
        settings.llm_fallback_provider,
        settings.llm_fallback_tool_mode,
    )
    return make_router(settings, primary, fallback)
