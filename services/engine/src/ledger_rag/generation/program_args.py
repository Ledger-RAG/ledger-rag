"""Tolerant reading of calculator arguments as small open-weight models write them.

Only the notation is normalized: ``null`` for unused fields, ``steps`` sent as a JSON string,
``[c1]`` for ``C1``, ``0`` for ``#0``, ``sum`` for ``table_sum`` and quotes that differ from the
evidence in whitespace, case or pipes. What a program may compute, and that every number is
bound to evidence, is still decided by ``generation.program``; anything not recognized here is
passed through for it to reject with a correctable message.
"""

import ast
import json
import re
from collections.abc import Mapping
from typing import Any

_ALIASES = {
    "plus": "add",
    "sub": "subtract",
    "minus": "subtract",
    "difference": "subtract",
    "mul": "multiply",
    "times": "multiply",
    "product": "multiply",
    "div": "divide",
    "pow": "exp",
    "power": "exp",
    "greater_than": "greater",
    "gt": "greater",
    "pct_change": "percent_change",
    "percentage_change": "percent_change",
    "percent_growth": "percent_change",
    "growth_rate": "percent_change",
    "sum": "table_sum",
    "total": "table_sum",
    "average": "table_average",
    "avg": "table_average",
    "mean": "table_average",
    "max": "table_max",
    "maximum": "table_max",
    "min": "table_min",
    "minimum": "table_min",
}
_CITATION_ID = re.compile(r"[\[(\u3010]?\s*[Cc](\d{1,3})\s*[\])\u3011]?")
_REF = re.compile(r"(?:#|step\s*#?)?\s*(\d{1,2})", re.IGNORECASE)


def loads_lenient(text: str) -> Any:
    """JSON as models emit it: code fences, trailing commas, Python literals.

    Raises ``ValueError``; nothing is evaluated beyond literals.
    """
    text = re.sub(r"^\s*```[a-z]*\s*|\s*```\s*$", "", text.strip())
    for candidate in (text, re.sub(r",\s*([}\]])", r"\1", text)):
        try:
            return json.loads(candidate, strict=False)
        except ValueError:
            continue
    try:
        return ast.literal_eval(text)
    except (ValueError, SyntaxError, MemoryError, RecursionError, TypeError):
        raise ValueError("not a JSON value") from None


def _without_nulls(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: item for key, item in value.items() if item is not None}
    return value


def _argument(raw: Any) -> Any:
    if isinstance(raw, str):
        text = raw.strip()
        if re.fullmatch(r"#\d{1,2}", text):
            return {"ref": text}
        if text.startswith("{"):
            try:
                raw = loads_lenient(text)
            except ValueError:
                return raw
        elif re.fullmatch(r"[\d.]+", text):
            return {"constant": text}
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        return {"constant": raw}
    raw = _without_nulls(raw)
    if not isinstance(raw, dict):
        return raw
    if isinstance(raw.get("citation_id"), str) and (
        match := _CITATION_ID.fullmatch(raw["citation_id"].strip())
    ):
        raw = {**raw, "citation_id": f"C{int(match.group(1))}"}
    if set(raw) == {"ref"} and not isinstance(raw["ref"], bool):
        match = _REF.fullmatch(str(raw["ref"]).strip())
        if match:
            raw = {"ref": f"#{int(match.group(1))}"}
    return raw


def _step(raw: Any) -> Any:
    raw = _without_nulls(raw)
    if not isinstance(raw, dict):
        return raw
    step = dict(raw)
    if isinstance(step.get("args"), str):
        try:
            step["args"] = loads_lenient(step["args"])
        except ValueError:
            return step
    if isinstance(step.get("args"), list):
        step["args"] = [_argument(item) for item in step["args"]]
    if isinstance(step.get("op"), str):
        op = re.sub(r"[\s-]+", "_", step["op"].strip().lower())
        op = _ALIASES.get(op, op)
        if op == "add" and isinstance(step.get("args"), list) and len(step["args"]) > 2:
            op = "table_sum"
        step["op"] = op
    return step


def normalize_arguments(arguments: Any) -> Any:
    """``arguments`` in the notation ``run_program`` documents, where the intent is clear."""
    if isinstance(arguments, list):
        arguments = {"steps": arguments}
    arguments = _without_nulls(arguments)
    if not isinstance(arguments, dict):
        return arguments
    if set(arguments) == {"op", "args"}:
        arguments = {"steps": [arguments]}
    steps = arguments.get("steps")
    if isinstance(steps, str):
        try:
            steps = loads_lenient(steps)
        except ValueError:
            return arguments
    if isinstance(steps, dict) and set(steps) >= {"op", "args"}:
        steps = [steps]
    if isinstance(steps, list):
        return {**arguments, "steps": [_step(step) for step in steps]}
    return arguments


def _folded(text: str) -> tuple[str, list[int]]:
    """``text`` without layout (case, spaces, pipes, emphasis) and each kept offset."""
    kept: list[str] = []
    offsets: list[int] = []
    gap = False
    for offset, char in enumerate(text):
        if char.isspace() or char in "|*\u00a0":
            gap = True
            continue
        if gap and kept and kept[-1].isdigit() and char.isdigit():
            kept.append(" ")  # "2023 120" never folds into one number.
            offsets.append(offset)
        gap = False
        kept.append(char.lower()[0])
        offsets.append(offset)
    return "".join(kept), offsets


def locate(quote: str, text: str) -> list[tuple[int, int]]:
    """Spans of ``text`` that are ``quote`` exactly, else ignoring layout and case."""
    spans = [(match.start(), match.end()) for match in re.finditer(re.escape(quote), text)]
    if spans:
        return spans
    needle, _ = _folded(quote)
    folded, offsets = _folded(text)
    if not needle:
        return []
    return [
        (offsets[match.start()], offsets[match.end() - 1] + 1)
        for match in re.finditer(re.escape(needle), folded)
    ]
