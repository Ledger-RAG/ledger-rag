import json
from typing import Any

import httpx
import pytest
from pydantic import SecretStr

from ledger_rag.core.config import Settings
from ledger_rag.generation.providers import (
    AnthropicProvider,
    ExtractiveProvider,
    OpenAIProvider,
    ProviderError,
    make_provider,
)
from ledger_rag.generation.router import RouterProvider


def settings(provider: str = "openai", base: str = "https://custom.test/v1") -> Settings:
    return Settings(
        demo_token=SecretStr("demo-test-token"),
        provider=provider,  # type: ignore[arg-type]
        llm_model="test-model",
        llm_api_key=SecretStr("secret-key"),
        llm_base_url=base,
    )


async def transport(
    provider: OpenAIProvider | AnthropicProvider,
    response: Any,
    *,
    status: int = 200,
) -> list[httpx.Request]:
    requests: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(status, json=response)

    await provider._client.aclose()
    provider._client = httpx.AsyncClient(transport=httpx.MockTransport(handle))
    return requests


async def test_openai_normalizes_tools_and_preserves_history() -> None:
    provider = OpenAIProvider(settings())
    requests = await transport(
        provider,
        {
            "choices": [
                {
                    "message": {
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call-1",
                                "type": "function",
                                "function": {"name": "lookup", "arguments": '{"term":"cash"}'},
                            }
                        ],
                    }
                }
            ]
        },
    )
    messages: list[dict[str, Any]] = [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "previous", "name": "lookup", "arguments": {"term": "debt"}}],
        },
        {"role": "tool", "tool_call_id": "previous", "content": '{"value":10}'},
        {"role": "user", "content": "cash?"},
    ]
    tools = [
        {
            "type": "function",
            "function": {
                "name": "lookup",
                "parameters": {"type": "object"},
            },
        }
    ]
    result = await provider.complete(messages, tools)
    assert result == {
        "content": "",
        "tool_calls": [{"id": "call-1", "name": "lookup", "arguments": {"term": "cash"}}],
    }
    body = json.loads(requests[0].content)
    assert str(requests[0].url) == "https://custom.test/v1/chat/completions"
    assert requests[0].headers["authorization"] == "Bearer secret-key"
    assert body["tools"] == tools
    assert body["messages"][0]["tool_calls"][0]["function"]["arguments"] == '{"term": "debt"}'
    assert body["messages"][1] == messages[1]
    assert messages[0]["tool_calls"][0]["arguments"] == {"term": "debt"}
    await provider.close()
    assert provider._client.is_closed


@pytest.mark.parametrize(
    "base",
    [
        "https://custom.test/v1/",
        "https://custom.test/v1/messages",
    ],
)
async def test_anthropic_converts_parallel_tools_and_results(base: str) -> None:
    provider = AnthropicProvider(settings("anthropic", base))
    requests = await transport(
        provider,
        {
            "content": [
                {"type": "text", "text": "Evidence [C1]"},
                {"type": "tool_use", "id": "new", "name": "lookup", "input": {"term": "cash"}},
            ]
        },
    )
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": "Grounded only."},
        {"role": "user", "content": "Question"},
        {
            "role": "assistant",
            "content": "Checking",
            "tool_calls": [
                {"id": "one", "name": "lookup", "arguments": {"term": "one"}},
                {"id": "two", "function": {"name": "lookup", "arguments": '{"term":"two"}'}},
            ],
        },
        {"role": "tool", "tool_call_id": "one", "content": "{}"},
        {"role": "tool", "tool_call_id": "two", "content": "{}"},
    ]
    result = await provider.complete(
        messages,
        [
            {
                "type": "function",
                "function": {
                    "name": "lookup",
                    "description": "Find evidence",
                    "parameters": {"type": "object"},
                },
            }
        ],
    )
    assert result["tool_calls"] == [{"id": "new", "name": "lookup", "arguments": {"term": "cash"}}]
    body = json.loads(requests[0].content)
    assert str(requests[0].url) == "https://custom.test/v1/messages"
    assert requests[0].headers["x-api-key"] == "secret-key"
    assert requests[0].headers["anthropic-version"] == "2023-06-01"
    assert body["system"] == "Grounded only."
    assert len(body["messages"]) == 3
    assert body["messages"][1]["content"][2] == {
        "type": "tool_use",
        "id": "two",
        "name": "lookup",
        "input": {"term": "two"},
    }
    assert body["messages"][2]["content"] == [
        {"type": "tool_result", "tool_use_id": "one", "content": "{}"},
        {"type": "tool_result", "tool_use_id": "two", "content": "{}"},
    ]
    assert body["tools"][0]["input_schema"] == {"type": "object"}
    await provider.close()


@pytest.mark.parametrize("provider_type", [OpenAIProvider, AnthropicProvider])
@pytest.mark.parametrize(("status", "attempts"), [(400, 1), (401, 1), (429, 3), (500, 3)])
async def test_http_errors_are_sanitized_and_only_transient_ones_retried(
    provider_type: type[OpenAIProvider] | type[AnthropicProvider], status: int, attempts: int
) -> None:
    provider = provider_type(settings())
    requests = await transport(provider, {"error": "secret-key PROMPT"}, status=status)
    with pytest.raises(ProviderError) as error:
        await provider.complete([{"role": "user", "content": "PROMPT"}])
    assert str(status) in str(error.value)
    assert "secret-key" not in str(error.value) and "PROMPT" not in str(error.value)
    assert len(requests) == attempts
    await provider.close()


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"choices": []},
        {"choices": [{"message": {"content": 1}}]},
        {"choices": [{"message": {"content": None}}]},
        {"choices": [{"message": {"content": None}, "finish_reason": "length"}]},
        {"choices": [{"message": {"content": "", "tool_calls": ["one"]}}]},
    ],
)
async def test_openai_invalid_response(payload: Any) -> None:
    provider = OpenAIProvider(settings())
    await transport(provider, payload)
    with pytest.raises(ProviderError, match="Invalid OpenAI"):
        await provider.complete([])
    await provider.close()


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"content": []},
        {"content": [{"type": "text", "text": None}]},
        {"content": [{"type": "tool_use", "name": "lookup", "input": {}}]},
    ],
)
async def test_anthropic_invalid_response(payload: Any) -> None:
    provider = AnthropicProvider(settings())
    await transport(provider, payload)
    with pytest.raises(ProviderError, match="Invalid Anthropic"):
        await provider.complete([])
    await provider.close()


async def test_timeout_and_invalid_json() -> None:
    provider = OpenAIProvider(settings())
    assert provider._client.timeout.read == 20
    assert provider._client.timeout.connect == 5
    await provider._client.aclose()

    def timeout(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("secret-key PROMPT", request=request)

    provider._client = httpx.AsyncClient(transport=httpx.MockTransport(timeout))
    with pytest.raises(ProviderError, match="transport failure"):
        await provider.complete([])
    await provider.close()
    provider._client = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda request: httpx.Response(200, content=b"not json"))
    )
    with pytest.raises(ProviderError, match="invalid JSON"):
        await provider.complete([])
    await provider.close()


async def test_extractive_quotes_evidence_or_abstains() -> None:
    provider = ExtractiveProvider()
    message = {
        "role": "user",
        "content": json.dumps(
            {
                "question": "What was revenue?",
                "profile": "voice",
                "evidence": [{"id": "C1", "text": "Revenue was $100. Debt was $20."}],
            }
        ),
    }
    assert await provider.complete([{"role": "system", "content": "Grounded."}, message]) == {
        "content": "Revenue was $100. [C1]",
        "tool_calls": [],
    }
    message["content"] = json.dumps(
        {
            "question": "What are dividends?",
            "evidence": [{"id": "C1", "text": "Revenue was $100."}],
        }
    )
    assert (await provider.complete([message]))["content"] == ""
    assert (await provider.complete([{"role": "user", "content": "guess"}]))["content"] == ""
    await provider.close()


@pytest.mark.parametrize(
    "question",
    [
        "What was revenue in 2025?",
        "What was FY2025 revenue?",
        "What was fiscal year 2025 revenue?",
    ],
)
async def test_extractive_single_year_excludes_other_periods(question: str) -> None:
    provider = ExtractiveProvider()
    result = await provider.complete(
        [
            {
                "role": "user",
                "content": json.dumps(
                    {
                        "question": question,
                        "evidence": [
                            {"id": "C1", "text": "Revenue in 2024 was $100."},
                            {"id": "C2", "text": "Revenue in 2025 was $120."},
                            {
                                "id": "C3",
                                "text": "Revenue was $80.",
                                "title": "2023 Results",
                                "published_at": "2025-01-01",
                            },
                        ],
                    }
                ),
            }
        ]
    )
    assert result["content"] == "Revenue in 2025 was $120. [C2]"
    await provider.close()


@pytest.mark.parametrize(
    "evidence",
    [
        [{"id": "C1", "text": "Revenue was $100."}],
        [{"id": "C1", "text": "Revenue was $100.", "published_at": "2025-01-01"}],
        [{"id": "C1", "text": "Revenue was $100.", "title": "2024 and 2025 Results"}],
        [{"id": "C1", "text": "Revenue was $100. Debt in 2024 was $20.", "title": "2025 Results"}],
        [{"id": "C1", "text": "Revenue was $100. In 2025 management announced buybacks."}],
        [
            {
                "id": "C1",
                "text": "Revenue in 2025 was $100. Revenue in 2024 was $90.",
                "title": "2025 Results",
            }
        ],
    ],
)
async def test_extractive_single_year_handles_ambiguous_context(evidence: Any) -> None:
    provider = ExtractiveProvider()
    result = await provider.complete(
        [
            {
                "role": "user",
                "content": json.dumps(
                    {
                        "question": "What was revenue in 2025?",
                        "evidence": evidence,
                    }
                ),
            }
        ]
    )
    if "Revenue in 2025" in evidence[0]["text"]:
        assert result["content"] == "Revenue in 2025 was $100. [C1]"
    elif evidence[0].get("title") == "2025 Results":
        assert result["content"] == "Revenue was $100. [C1]"
    else:
        assert result["content"] == ""
    await provider.close()


async def test_extractive_unambiguous_title_preserves_multiple_document_evidence() -> None:
    provider = ExtractiveProvider()
    result = await provider.complete(
        [
            {
                "role": "user",
                "content": json.dumps(
                    {
                        "question": "What was Acme and Beta revenue in 2025?",
                        "evidence": [
                            {
                                "id": "C1",
                                "title": "Acme FY2025 Results",
                                "text": "Acme revenue was $100.",
                            },
                            {
                                "id": "C2",
                                "title": "Beta 2025 Results",
                                "text": "Beta revenue was $200.",
                            },
                            {
                                "id": "C3",
                                "title": "Acme 2024 Results",
                                "text": "Acme revenue was $90.",
                            },
                        ],
                    }
                ),
            }
        ]
    )
    assert result["content"] == "Acme revenue was $100. [C1]\n\nBeta revenue was $200. [C2]"
    await provider.close()


@pytest.mark.parametrize(
    "question",
    [
        "Compare revenue in 2024 and 2025.",
        "How did revenue change in 2025 versus the prior year?",
        "What was revenue growth in 2025?",
        "What revenue was reported as of 2025?",
        "What was revenue before 2025?",
    ],
)
async def test_extractive_comparisons_and_ranges_preserve_lexical_evidence(question: str) -> None:
    provider = ExtractiveProvider()
    result = await provider.complete(
        [
            {
                "role": "user",
                "content": json.dumps(
                    {
                        "question": question,
                        "evidence": [
                            {"id": "C1", "text": "Revenue in 2024 was $100."},
                            {"id": "C2", "text": "Revenue in 2025 was $120."},
                        ],
                    }
                ),
            }
        ]
    )
    assert "[C1]" in result["content"] and "[C2]" in result["content"]
    await provider.close()


async def test_extractive_year_overlap_alone_does_not_answer_unrelated_topic() -> None:
    provider = ExtractiveProvider()
    result = await provider.complete(
        [
            {
                "role": "user",
                "content": json.dumps(
                    {
                        "question": "What were dividends in 2025?",
                        "evidence": [{"id": "C1", "text": "Revenue in 2025 was $120."}],
                    }
                ),
            }
        ]
    )
    assert result["content"] == ""
    await provider.close()


@pytest.mark.parametrize("year", [1998, 2021, 2028])
async def test_extractive_period_rule_is_not_specific_to_one_year(year: int) -> None:
    provider = ExtractiveProvider()
    result = await provider.complete(
        [
            {
                "role": "user",
                "content": json.dumps(
                    {
                        "question": f"What was revenue in {year}?",
                        "evidence": [
                            {"id": "C1", "text": f"Revenue in {year - 1} was $100."},
                            {"id": "C2", "text": f"Revenue in {year} was $120."},
                        ],
                    }
                ),
            }
        ]
    )
    assert result["content"] == f"Revenue in {year} was $120. [C2]"
    await provider.close()


async def test_extractive_mixed_year_sentence_preserves_full_restatement_attribution() -> None:
    provider = ExtractiveProvider()
    evidence = [
        {
            "id": "C1",
            "text": "In 2025 the company restated 2024 revenue to $100.",
        }
    ]
    result = await provider.complete(
        [
            {
                "role": "user",
                "content": json.dumps(
                    {
                        "question": "What was revenue in 2025?",
                        "evidence": evidence,
                    }
                ),
            }
        ]
    )
    assert result["content"] == "In 2025 the company restated 2024 revenue to $100. [C1]"
    result = await provider.complete(
        [
            {
                "role": "user",
                "content": json.dumps(
                    {
                        "question": "Compare revenue reporting in 2024 and 2025.",
                        "evidence": evidence,
                    }
                ),
            }
        ]
    )
    assert result["content"] == "In 2025 the company restated 2024 revenue to $100. [C1]"
    await provider.close()


@pytest.mark.parametrize("separator", [", compared with ", " compared to ", "; versus "])
async def test_extractive_quotes_full_target_period_comparative_sentence(
    separator: str,
) -> None:
    provider = ExtractiveProvider()
    text = (
        "In fiscal year 2024 Acme revenue was USD 120 million"
        + separator
        + "revenue of USD 100 million in fiscal year 2023."
    )
    evidence = [
        {"id": "C1", "text": text},
        {"id": "C2", "text": "Revenue in fiscal year 2023 was USD 100 million."},
    ]
    result = await provider.complete(
        [
            {
                "role": "user",
                "content": json.dumps(
                    {
                        "question": "What was Acme revenue in fiscal year 2024?",
                        "evidence": evidence,
                    }
                ),
            }
        ]
    )
    assert result["content"] == f"{text} [C1]"
    comparison = await provider.complete(
        [
            {
                "role": "user",
                "content": json.dumps(
                    {
                        "question": "Compare revenue in fiscal years 2023 and 2024.",
                        "evidence": evidence[:1],
                    }
                ),
            }
        ]
    )
    assert comparison["content"] == f"{text} [C1]"
    await provider.close()


async def test_extractive_does_not_remove_prior_period_attribution_after_year_heading() -> None:
    provider = ExtractiveProvider()
    result = await provider.complete(
        [
            {
                "role": "user",
                "content": json.dumps(
                    {
                        "question": "What was revenue in 2025?",
                        "evidence": [
                            {
                                "id": "C1",
                                "text": "In 2025, the company restated revenue in 2024 to $100.",
                            }
                        ],
                    }
                ),
            }
        ]
    )
    assert result["content"] == ("In 2025, the company restated revenue in 2024 to $100. [C1]")
    await provider.close()


async def test_extractive_comparative_quote_preserves_numeric_thousands_separator() -> None:
    provider = ExtractiveProvider()
    result = await provider.complete(
        [
            {
                "role": "user",
                "content": json.dumps(
                    {
                        "question": "What was revenue in 2025?",
                        "evidence": [
                            {
                                "id": "C1",
                                "text": "Revenue in 2025 was $1,200, compared with $900 in 2024.",
                            }
                        ],
                    }
                ),
            }
        ]
    )
    assert result["content"] == "Revenue in 2025 was $1,200, compared with $900 in 2024. [C1]"
    await provider.close()


OK_RESPONSES: dict[type, dict[str, Any]] = {
    OpenAIProvider: {"choices": [{"message": {"content": "ok"}}]},
    AnthropicProvider: {"content": [{"type": "text", "text": "ok"}]},
}


@pytest.mark.parametrize("provider_type", [OpenAIProvider, AnthropicProvider])
async def test_unset_generation_controls_are_omitted(
    provider_type: type[OpenAIProvider] | type[AnthropicProvider],
) -> None:
    provider = provider_type(settings())
    requests = await transport(provider, OK_RESPONSES[provider_type])
    await provider.complete([{"role": "user", "content": "q"}])
    body = json.loads(requests[0].content)
    assert not {"temperature", "seed", "reasoning_effort", "max_completion_tokens"} & set(body)
    # Anthropic requires a token cap; OpenAI-compatible servers choose their own.
    assert body.get("max_tokens") == (2048 if provider_type is AnthropicProvider else None)
    await provider.close()


@pytest.mark.parametrize("parameter", ["max_tokens", "max_completion_tokens"])
async def test_openai_sends_configured_generation_controls(parameter: str) -> None:
    configured = settings().model_copy(
        update={
            "llm_temperature": 0.0,
            "llm_max_tokens": 900,
            "llm_max_tokens_parameter": parameter,
            "llm_seed": 7,
            "llm_reasoning_effort": "low",
        }
    )
    provider = OpenAIProvider(configured)
    requests = await transport(provider, OK_RESPONSES[OpenAIProvider])
    await provider.complete([{"role": "user", "content": "q"}])
    body = json.loads(requests[0].content)
    assert {key: body.get(key) for key in ("temperature", parameter, "seed")} == {
        "temperature": 0.0,
        parameter: 900,
        "seed": 7,
    }
    assert body["reasoning_effort"] == "low"
    assert len({"max_tokens", "max_completion_tokens"} & set(body)) == 1
    await provider.close()


async def test_openai_merges_extra_body_for_self_hosted_servers() -> None:
    extra = {"chat_template_kwargs": {"enable_thinking": False}, "top_k": 20}
    configured = settings().model_copy(update={"llm_extra_body": extra, "llm_temperature": 0.0})
    provider = OpenAIProvider(configured)
    requests = await transport(provider, OK_RESPONSES[OpenAIProvider])
    await provider.complete([{"role": "user", "content": "q"}])
    body = json.loads(requests[0].content)
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert body["top_k"] == 20 and body["temperature"] == 0.0
    assert body["model"] == "test-model" and body["messages"][0]["content"] == "q"
    await provider.close()


def test_extra_body_is_parsed_from_env_and_validated(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LEDGER_DEMO_TOKEN", "demo-test-token")
    monkeypatch.setenv(
        "LEDGER_LLM_EXTRA_BODY", '{"chat_template_kwargs": {"enable_thinking": false}}'
    )
    assert Settings().llm_extra_body == {"chat_template_kwargs": {"enable_thinking": False}}
    for reserved in ("model", "messages", "stream", "temperature", "max_tokens", "tools"):
        with pytest.raises(ValueError, match=reserved):
            Settings.model_validate({**settings().model_dump(), "llm_extra_body": {reserved: 1}})
    with pytest.raises(ValueError, match="4 KiB"):
        Settings.model_validate({**settings().model_dump(), "llm_extra_body": {"x": "y" * 5000}})
    with pytest.raises(ProviderError, match="OpenAI-compatible"):
        AnthropicProvider(settings("anthropic").model_copy(update={"llm_extra_body": {"a": 1}}))


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ({"content": "42.5", "reasoning_content": "step by step"}, "42.5"),
        ({"content": "42.5", "reasoning": "step by step"}, "42.5"),
        ({"content": "<think>add rows</think>\n\n42.5"}, "42.5"),
        ({"content": "add rows\n</think>\n\n42.5"}, "42.5"),
        ({"content": "plain answer", "tool_calls": None}, "plain answer"),
    ],
)
async def test_openai_never_surfaces_reasoning(message: dict[str, Any], expected: str) -> None:
    provider = OpenAIProvider(settings())
    await transport(provider, {"choices": [{"message": message}]})
    result = await provider.complete([{"role": "user", "content": "q"}])
    assert result == {"content": expected, "tool_calls": []}
    await provider.close()


@pytest.mark.parametrize(
    "message",
    [
        {"content": None, "reasoning_content": "thinking until the token cap"},
        {"content": "<think>thinking until the token cap"},
    ],
)
async def test_openai_reasoning_without_answer_is_a_clear_error(message: dict[str, Any]) -> None:
    provider = OpenAIProvider(settings())
    await transport(provider, {"choices": [{"message": message}]})
    with pytest.raises(ProviderError, match="reasoning without an answer"):
        await provider.complete([{"role": "user", "content": "q"}])
    await provider.close()


async def test_anthropic_sends_configured_generation_controls() -> None:
    configured = settings("anthropic").model_copy(
        update={"llm_temperature": 0.2, "llm_max_tokens": 512}
    )
    provider = AnthropicProvider(configured)
    requests = await transport(provider, OK_RESPONSES[AnthropicProvider])
    await provider.complete([{"role": "user", "content": "q"}])
    body = json.loads(requests[0].content)
    assert body["temperature"] == 0.2 and body["max_tokens"] == 512
    await provider.close()


@pytest.mark.parametrize(
    "update", [{"llm_seed": 1}, {"llm_reasoning_effort": "high"}, {"llm_temperature": 1.5}]
)
def test_anthropic_rejects_unsupported_generation_controls(update: dict[str, Any]) -> None:
    with pytest.raises(ProviderError):
        AnthropicProvider(settings("anthropic").model_copy(update=update))


@pytest.mark.parametrize(
    "update",
    [
        {"llm_temperature": -0.1},
        {"llm_temperature": 2.1},
        {"llm_max_tokens": 0},
        {"llm_seed": -1},
        {"llm_reasoning_effort": "extreme"},
        {"llm_max_tokens_parameter": "max_output_tokens"},
    ],
)
def test_generation_settings_are_validated(update: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        Settings.model_validate({**settings().model_dump(), **update})


async def test_factory() -> None:
    for name, cls in [
        ("extractive", ExtractiveProvider),
        ("openai", OpenAIProvider),
        ("anthropic", AnthropicProvider),
    ]:
        provider = make_provider(settings(name))
        assert isinstance(provider, cls)
        await provider.close()


@pytest.mark.parametrize("provider_type", [OpenAIProvider, AnthropicProvider])
async def test_search_evidence_tool_round_trip(
    provider_type: type[OpenAIProvider] | type[AnthropicProvider],
) -> None:
    provider = provider_type(settings())
    response = (
        {"choices": [{"message": {"content": "Revenue increased. [C1]"}}]}
        if provider_type is OpenAIProvider
        else {"content": [{"type": "text", "text": "Revenue increased. [C1]"}]}
    )
    requests = await transport(provider, response)
    history: list[dict[str, Any]] = [
        {"role": "user", "content": "What was revenue?"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "search-1",
                    "name": "search_evidence",
                    "arguments": {"question": "revenue"},
                }
            ],
        },
        {
            "role": "tool",
            "name": "search_evidence",
            "tool_call_id": "search-1",
            "content": '{"evidence":[{"id":"C1","text":"Revenue increased."}]}',
        },
    ]
    result = await provider.complete(
        history,
        [
            {
                "type": "function",
                "function": {
                    "name": "search_evidence",
                    "parameters": {
                        "type": "object",
                        "properties": {"question": {"type": "string"}},
                        "required": ["question"],
                    },
                },
            }
        ],
    )
    assert result == {"content": "Revenue increased. [C1]", "tool_calls": []}
    body = json.loads(requests[0].content)
    if provider_type is OpenAIProvider:
        assert body["messages"][1]["tool_calls"][0]["function"]["name"] == "search_evidence"
        assert body["messages"][2]["name"] == "search_evidence"
    else:
        assert body["messages"][1]["content"][0]["name"] == "search_evidence"
        assert body["messages"][1]["content"][0]["input"] == {"question": "revenue"}
        assert body["messages"][2]["content"][0]["tool_use_id"] == "search-1"
    await provider.close()


# --- Empty, truncated and withheld completions ----------------------------------------------

LOOKUP = [
    {"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}},
]
USER = [{"role": "user", "content": "q"}]


def choice(message: dict[str, Any], reason: str | None = "stop") -> dict[str, Any]:
    return {"choices": [{"message": message, "finish_reason": reason}]}


async def openai_result(
    response: dict[str, Any], tools: Any = None, **options: Any
) -> dict[str, Any]:
    provider = OpenAIProvider(settings(), **options)
    await transport(provider, response)
    try:
        return await provider.complete(USER, tools)
    finally:
        await provider.close()


async def anthropic_result(response: dict[str, Any]) -> dict[str, Any]:
    provider = AnthropicProvider(settings("anthropic"))
    await transport(provider, response)
    try:
        return await provider.complete(USER)
    finally:
        await provider.close()


@pytest.mark.parametrize(
    "response",
    [
        choice({"content": None}),
        choice({"content": ""}),
        choice({"content": None, "reasoning_content": "The evidence has no revenue."}),
        choice({"content": "Partial text", "refusal": None}, "content_filter"),
    ],
)
async def test_openai_empty_answer_is_not_an_error(response: dict[str, Any]) -> None:
    assert await openai_result(response) == {"content": "", "tool_calls": []}


@pytest.mark.parametrize(
    "response",
    [
        {"content": [], "stop_reason": "end_turn"},
        {"content": [{"type": "thinking", "thinking": "..."}], "stop_reason": "end_turn"},
        {"content": [{"type": "text", "text": "Partial"}], "stop_reason": "refusal"},
    ],
)
async def test_anthropic_empty_answer_is_not_an_error(response: dict[str, Any]) -> None:
    assert await anthropic_result(response) == {"content": "", "tool_calls": []}


async def test_truncated_completions_are_marked() -> None:
    partial = "Revenue was USD 120"
    assert await openai_result(choice({"content": partial}, "length")) == {
        "content": partial,
        "tool_calls": [],
        "truncated": True,
    }
    for reason in ("max_tokens", "model_context_window_exceeded"):
        response = {"content": [{"type": "text", "text": partial}], "stop_reason": reason}
        assert (await anthropic_result(response))["truncated"] is True
    with pytest.raises(ProviderError, match="LEDGER_LLM_MAX_TOKENS"):
        await anthropic_result(
            {"content": [{"type": "thinking", "thinking": "..."}], "stop_reason": "max_tokens"}
        )


# --- Malformed native tool calls stay correctable -------------------------------------------


@pytest.mark.parametrize(
    "arguments,expected",
    [
        ('{"term": "cash"}', {"term": "cash"}),
        ({"term": "cash"}, {"term": "cash"}),
        ('```json\n{"term": "cash"}\n```', {"term": "cash"}),
        ('{"term": "cash",}', {"term": "cash"}),
        ("{'term': 'cash', 'exact': True}", {"term": "cash", "exact": True}),
        ('"{\\"term\\": \\"cash\\"}"', {"term": "cash"}),
        ('{"term": "cash"}}', {"term": "cash"}),
        ("", {}),
        (None, {}),
    ],
)
async def test_repairable_tool_arguments(arguments: Any, expected: dict[str, Any]) -> None:
    call = {"id": "one", "function": {"name": "lookup", "arguments": arguments}}
    result = await openai_result(choice({"content": None, "tool_calls": [call]}), LOOKUP)
    assert result["tool_calls"] == [{"id": "one", "name": "lookup", "arguments": expected}]


@pytest.mark.parametrize("arguments", ["[]", '{"term": "ca', "cash", 7])
async def test_unusable_tool_arguments_become_a_correctable_error(arguments: Any) -> None:
    call = {"id": "one", "function": {"name": "lookup", "arguments": arguments}}
    result = await openai_result(choice({"content": None, "tool_calls": [call]}), LOOKUP)
    [parsed] = result["tool_calls"]
    assert parsed["arguments"] == {} and "valid JSON" in parsed["arguments_error"]


async def test_missing_and_duplicate_call_ids_are_replaced() -> None:
    function = {"name": "lookup", "arguments": "{}"}
    calls = [{"function": function}, {"id": "a", "function": function}] * 2
    result = await openai_result(choice({"content": None, "tool_calls": calls}), LOOKUP)
    ids = [call["id"] for call in result["tool_calls"]]
    assert len(set(ids)) == 4 and ids[1] == "a"
    assert all(len(value) == 9 and value.isalnum() for value in (ids[0], ids[2], ids[3]))


@pytest.mark.parametrize(
    "content",
    [
        '<tool_call>\n{"name": "lookup", "arguments": {"term": "cash"}}\n</tool_call>',
        "<tool_call>\n<function=lookup>\n<parameter=term>\ncash\n</parameter>\n</function>\n"
        "</tool_call>",
        '<function=lookup>{"term": "cash"}</function>',
        '[TOOL_CALLS][{"name": "lookup", "arguments": {"term": "cash"}}]',
        '[TOOL_CALLS]lookup{"term": "cash"}',
        '<|python_tag|>{"name": "lookup", "parameters": {"term": "cash"}}',
        '```json\n{"name": "lookup", "arguments": {"term": "cash"}}\n```',
        '{"name": "lookup", "parameters": {"term": "cash"}}',
        "<|channel|>analysis<|message|>Need a lookup.<|end|><|start|>assistant<|channel|>"
        'commentary to=functions.lookup <|constrain|>json<|message|>{"term": "cash"}<|call|>',
    ],
)
async def test_tool_calls_written_as_text_are_recovered(content: str) -> None:
    result = await openai_result(choice({"content": content}), LOOKUP)
    [call] = result["tool_calls"]
    assert (call["name"], call["arguments"]) == ("lookup", {"term": "cash"})
    assert result["content"] == ""


async def test_text_is_only_read_as_a_call_when_that_tool_was_offered() -> None:
    other = '{"name": "delete_everything", "arguments": {}}'
    assert (await openai_result(choice({"content": other}), LOOKUP))["tool_calls"] == []
    ours = '{"name": "lookup", "arguments": {}}'
    assert (await openai_result(choice({"content": ours})))["tool_calls"] == []


@pytest.mark.parametrize(
    "content,expected",
    [
        ("<thinking>9</thinking>Revenue rose. [C1]", "Revenue rose. [C1]"),
        ("<reasoning>9</reasoning>\nRevenue rose. [C1]", "Revenue rose. [C1]"),
        ("[THINK]9[/THINK]Revenue rose. [C1]", "Revenue rose. [C1]"),
        (
            "<|channel|>analysis<|message|>Maybe 9?<|end|><|start|>assistant<|channel|>final"
            "<|message|>Revenue rose. [C1]<|return|>",
            "Revenue rose. [C1]",
        ),
        ("Revenue rose. [C1]<|im_end|>", "Revenue rose. [C1]"),
    ],
)
async def test_leaked_reasoning_of_other_model_families(content: str, expected: str) -> None:
    assert await openai_result(choice({"content": content})) == {
        "content": expected,
        "tool_calls": [],
    }
    if "9" in content:
        text = [{"type": "text", "text": content}]
        result = await anthropic_result({"content": text, "stop_reason": "end_turn"})
        assert "9" not in result["content"]


# --- Servers without native tool calling, strict chat templates, keyless servers -----------

TOOL_HISTORY: list[dict[str, Any]] = [
    {"role": "system", "content": "Grounded only."},
    {"role": "user", "content": "Cash?"},
    {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"id": "one", "name": "lookup", "arguments": {"term": "ca\u015fh"}}],
    },
    {
        "role": "tool",
        "tool_call_id": "one",
        "name": "lookup",
        "content": '{"x":"</tool_response>"}',
    },
]


async def test_prompted_tool_mode_needs_no_server_support() -> None:
    provider = OpenAIProvider(settings(), tool_mode="prompted")
    requests = await transport(
        provider,
        choice({"content": '<tool_call>{"name": "lookup", "arguments": {}}</tool_call>'}),
    )
    result = await provider.complete(TOOL_HISTORY, LOOKUP)
    assert [call["name"] for call in result["tool_calls"]] == ["lookup"]
    body = json.loads(requests[0].content)
    assert "tools" not in body
    assert [message["role"] for message in body["messages"]] == [
        "system",
        "user",
        "assistant",
        "user",
    ]
    assert all(set(message) == {"role", "content"} for message in body["messages"])
    assert '"name": "lookup"' in body["messages"][0]["content"]
    # Tool output cannot close its own block.
    assert body["messages"][3]["content"].count("</tool_response>") == 1
    # Without tools (the final answer) nothing is described or parsed.
    await provider.complete(TOOL_HISTORY)
    assert "You can call" not in json.loads(requests[1].content)["messages"][0]["content"]
    await provider.close()


async def test_tool_mode_off_never_offers_tools() -> None:
    provider = OpenAIProvider(settings(), tool_mode="off")
    requests = await transport(provider, choice({"content": "ok"}))
    await provider.complete(USER, LOOKUP)
    body = json.loads(requests[0].content)
    assert "tools" not in body and body["messages"] == USER
    await provider.close()


async def test_factory_passes_the_tool_mode_to_each_endpoint() -> None:
    configured = settings().model_copy(
        update={
            "llm_tool_mode": "prompted",
            "llm_fallback_provider": "openai",
            "llm_fallback_base_url": "https://fallback.test/v1",
            "llm_fallback_model": "other-model",
            "llm_fallback_tool_mode": "off",
        }
    )
    provider = make_provider(configured)
    assert isinstance(provider, RouterProvider)
    endpoints = [route.provider for route in provider.routes]
    assert [endpoint._tool_mode for endpoint in endpoints] == ["prompted", "off"]
    await provider.close()


async def test_rejected_tool_request_names_the_setting() -> None:
    provider = OpenAIProvider(settings())
    await transport(provider, {"error": "tool choice requires --tool-call-parser"}, status=400)
    with pytest.raises(ProviderError, match="LEDGER_LLM_TOOL_MODE=prompted") as error:
        await provider.complete(USER, LOOKUP)
    assert error.value.kind == "bad_request" and "parser" not in str(error.value)
    with pytest.raises(ProviderError) as plain:
        await provider.complete(USER)
    assert "TOOL_MODE" not in str(plain.value)
    await provider.close()


async def test_openai_sends_alternating_roles_and_readable_unicode() -> None:
    provider = OpenAIProvider(settings())
    requests = await transport(provider, choice({"content": "ok"}))
    await provider.complete([{"role": "user", "content": "a"}, *USER, *TOOL_HISTORY[2:]])
    messages = json.loads(requests[0].content)["messages"]
    assert [message["role"] for message in messages] == ["user", "assistant", "tool"]
    assert messages[0]["content"] == "a\n\nq"
    assert messages[1]["tool_calls"][0]["function"]["arguments"] == '{"term": "ca\u015fh"}'
    await provider.close()


async def test_a_cut_emoji_in_tool_arguments_does_not_fail_the_next_request() -> None:
    provider = OpenAIProvider(settings())
    requests = await transport(provider, choice({"content": "ok"}))
    call = {"id": "one", "name": "lookup", "arguments": {"term": "cash \ud83d"}}
    history = [*TOOL_HISTORY[:2], {**TOOL_HISTORY[2], "tool_calls": [call]}, TOOL_HISTORY[3]]
    assert (await provider.complete(history))["content"] == "ok"
    messages = json.loads(requests[0].content)["messages"]
    assert messages[2]["tool_calls"][0]["function"]["arguments"] == '{"term": "cash ?"}'
    await provider.close()


async def test_anthropic_final_answer_keeps_tool_history_valid() -> None:
    provider = AnthropicProvider(settings("anthropic"))
    requests = await transport(provider, OK_RESPONSES[AnthropicProvider])
    await provider.complete(TOOL_HISTORY)
    body = json.loads(requests[0].content)
    assert [tool["name"] for tool in body["tools"]] == ["lookup"]
    assert body["tool_choice"] == {"type": "none"}
    await provider.complete(USER)
    assert "tools" not in json.loads(requests[1].content)
    await provider.close()


@pytest.mark.parametrize("provider_type", [OpenAIProvider, AnthropicProvider])
async def test_keyless_local_servers_get_no_credential_header(
    provider_type: type[OpenAIProvider] | type[AnthropicProvider],
) -> None:
    provider = provider_type(settings().model_copy(update={"llm_api_key": None}))
    requests = await transport(provider, OK_RESPONSES[provider_type])
    await provider.complete(USER)
    assert not {"authorization", "x-api-key"} & set(requests[0].headers)
    await provider.close()


async def test_extractive_states_the_scale_of_a_quoted_table_row() -> None:
    message = {
        "role": "user",
        "content": json.dumps(
            {
                "question": "What were net sales?",
                "evidence": [
                    {"id": "C1", "text": "(in millions)\nNet sales | $391,035\nDiluted EPS | 6.08"}
                ],
            }
        ),
    }
    result = await ExtractiveProvider().complete([message])
    assert result["content"] == "Net sales | $391,035 (in millions) [C1]"


async def test_a_call_can_replace_the_configured_temperature() -> None:
    configured = settings().model_copy(update={"llm_temperature": 0.2, "llm_seed": 7})
    provider = OpenAIProvider(configured)
    requests = await transport(provider, {"choices": [{"message": {"content": "ok"}}]})
    question = [{"role": "user", "content": "q"}]
    for temperature in (None, 0.0, 0.7):
        await provider.complete(question, temperature=temperature)
    bodies = [json.loads(request.content) for request in requests]
    assert [body["temperature"] for body in bodies] == [0.2, 0.0, 0.7]
    # A fixed seed would return the same text for every stochastic sample.
    assert [body.get("seed") for body in bodies] == [7, 7, None]
    await provider.close()

    messages_api = AnthropicProvider(settings("anthropic"))
    requests = await transport(messages_api, {"content": [{"type": "text", "text": "ok"}]})
    for temperature in (None, 0.7):
        await messages_api.complete(question, temperature=temperature)
    assert [json.loads(r.content).get("temperature") for r in requests] == [None, 0.7]
    await messages_api.close()
