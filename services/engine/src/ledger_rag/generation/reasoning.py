"""Separate model reasoning from answer text for OpenAI-compatible responses.

Reasoning servers (for example vLLM with ``--reasoning-parser``) return thinking in
``message.reasoning_content`` or ``message.reasoning``, not in ``content``. Without
a parser, or when a reply is truncated mid-thought, thinking leaks into ``content`` in the
delimiters of the model family: ``<think>`` (Qwen, DeepSeek), ``[THINK]`` (Magistral) or
harmony channels (gpt-oss). Callers keep only the answer part and never parse the reasoning.
"""

import re
from collections.abc import Mapping
from typing import Any

REASONING_FIELDS = ("reasoning_content", "reasoning")
_OPEN = r"(?:<(?:think|thinking|thought|reasoning)>|\[THINK\])"
_CLOSE = r"(?:</(?:think|thinking|thought|reasoning)>|\[/THINK\])"
_THINK_BLOCK = re.compile(rf"{_OPEN}.*?{_CLOSE}", re.I | re.S)
_THINK_OPEN = re.compile(_OPEN, re.I)
_THINK_CLOSE = re.compile(_CLOSE, re.I)
# gpt-oss "harmony": <|channel|>NAME ...<|message|>BODY<|end|>, repeated.
_CHANNEL = re.compile(
    r"(?:<\|start\|>\w*)?<\|channel\|>(?P<name>[^<]*)(?:<\|constrain\|>[^<]*)?<\|message\|>"
    r"(?P<body>.*?)(?:<\|(?:end|return|call)\|>|(?=<\|start\|>|<\|channel\|>)|\Z)",
    re.S,
)
_FUNCTION = re.compile(r"to=functions\.([\w-]+)")
SPECIAL_TOKENS = re.compile(r"<\|[^|<>\n]{1,40}\|>")


def split_reasoning(text: str) -> tuple[str, str]:
    """Return ``(answer, reasoning)`` for text that may contain leaked thinking.

    Handles closed blocks, a bare closing tag whose opening tag was part of the prompt
    (templates that open the assistant turn with ``<think>``), and an unterminated block
    from a truncated reply: everything after its opening tag is reasoning.
    """
    if "<|channel|>" in text:
        return _split_channels(text)
    reasoning: list[str] = []

    def keep(match: re.Match[str]) -> str:
        reasoning.append(match.group(0))
        return ""

    answer = _THINK_BLOCK.sub(keep, text)
    closes = list(_THINK_CLOSE.finditer(answer))
    if closes:
        reasoning.append(answer[: closes[-1].end()])
        answer = answer[closes[-1].end() :]
    opened = _THINK_OPEN.search(answer)
    if opened:
        reasoning.append(answer[opened.start() :])
        answer = answer[: opened.start()]
    return answer, "".join(reasoning)


def _split_channels(text: str) -> tuple[str, str]:
    """Keep the ``final`` channel; a function call becomes the common text notation."""
    answer: list[str] = []
    reasoning: list[str] = []
    for match in _CHANNEL.finditer(text):
        name, body = match.group("name"), match.group("body")
        function = _FUNCTION.search(name)
        if function:
            answer.append(
                f'<tool_call>{{"name": "{function.group(1)}", "arguments": {body}}}</tool_call>'
            )
        elif name.strip().startswith("final"):
            answer.append(body)
        else:
            reasoning.append(match.group(0))
    return "".join(answer), "".join(reasoning)


def message_reasoning(message: Mapping[str, Any]) -> str:
    """Server-separated reasoning text from a message or stream delta, if any."""
    for name in REASONING_FIELDS:
        value = message.get(name)
        if isinstance(value, str) and value:
            return value
    return ""
