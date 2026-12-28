import json
from collections.abc import Awaitable, Callable
from typing import Any

import structlog

from ledger_rag.core.models import (
    MAX_CITATIONS,
    ActivityTool,
    Calculation,
    Citation,
    Hit,
    Principal,
    QueryRequest,
)
from ledger_rag.external.errors import ExternalDataError
from ledger_rag.external.service import ExternalSession
from ledger_rag.external.tools import TOOL_PROVIDERS, ExternalToolName, run_external_tool
from ledger_rag.generation.evidence import citation_from_hit, evidence_payload
from ledger_rag.generation.program import ProgramError, execute_program, program_tool_result
from ledger_rag.orchestration.activity import ActivityCallback, activity

Retrieve = Callable[[QueryRequest, Principal], Awaitable[tuple[list[Hit], float]]]
logger = structlog.get_logger()


async def execute_tool(
    call: dict[str, Any],
    *,
    query: QueryRequest,
    principal: Principal | None,
    retrieve: Retrieve,
    citations: list[Citation],
    evidence_ids: set[str],
    on_activity: ActivityCallback | None,
    calculations: list[Calculation] | None = None,
    external: ExternalSession | None = None,
) -> dict[str, Any]:
    name, arguments = call.get("name"), call.get("arguments")
    if not isinstance(arguments, dict):
        arguments = {}
    allowed_search = (
        name == "search_evidence"
        and principal is not None
        and set(arguments) == {"question"}
        and isinstance(arguments["question"], str)
        and 0 < len(arguments["question"].strip()) <= 4000
    )
    # Program arguments are validated by execute_program, which returns correctable errors.
    allowed_calculator = name == "calculator" and isinstance(call.get("arguments"), dict)
    malformed = call.get("arguments_error")
    external_name: ExternalToolName | None = next(
        (item for item in TOOL_PROVIDERS if item == name), None
    )
    if external_name is not None and external is not None and not malformed:
        return await execute_external(
            call, external_name, external, citations, evidence_ids, on_activity
        )
    tool: ActivityTool | None = (
        "search_evidence" if allowed_search else "calculator" if allowed_calculator else None
    )
    async with activity(on_activity, "tool", tool=tool):
        result: dict[str, Any]
        if malformed and (tool or name == "search_evidence" or external_name):
            # The adapter could not read the arguments; the model can send the call again.
            result = {"error": f"{name} {malformed}"}
            logger.warning("tool_arguments_malformed")
        elif allowed_search and principal is not None:
            # Only the question changes; all filters and the original principal survive.
            search_query = query.model_copy(update={"question": arguments["question"]})
            additional, _ = await retrieve(search_query, principal)
            added = []
            for hit in additional:
                if hit.chunk.id in evidence_ids or len(citations) >= MAX_CITATIONS:
                    continue
                evidence_ids.add(hit.chunk.id)
                citation = citation_from_hit(hit, len(citations) + 1)
                citations.append(citation)
                added.append(evidence_payload(citation))
            result = {"evidence": added, "exhausted": not bool(added)}
        elif allowed_calculator:
            try:
                run = execute_program(arguments, citations, query.question)
            except ProgramError as exc:
                result = {"error": str(exc)}
                logger.warning("tool_input_rejected")
            except (TypeError, ValueError, ArithmeticError, KeyError, IndexError) as exc:
                # Defense in depth: malformed arguments must never become a 500.
                result = {"error": "calculator arguments could not be parsed; check the schema"}
                logger.warning("tool_input_rejected", error_class=type(exc).__name__)
            else:
                if calculations is not None:
                    calculations.append(run.calculation)
                result = program_tool_result(run.calculation, run.unknown_scale)
        else:
            result = {"error": "Tool or arguments are not allowed"}
            if name == "search_evidence" and principal is not None:
                result["expected"] = {"question": "a more precise search query"}
            logger.warning("tool_call_rejected")
    return {
        "role": "tool",
        "tool_call_id": call["id"],
        "name": name,
        "content": json.dumps(result, ensure_ascii=False),
    }


async def execute_external(
    call: dict[str, Any],
    name: ExternalToolName,
    session: ExternalSession,
    citations: list[Citation],
    evidence_ids: set[str],
    callback: ActivityCallback | None,
) -> dict[str, Any]:
    from ledger_rag.core.models import ACTIVITY_KINDS, Activity, ActivityOutcome
    from ledger_rag.orchestration.activity import activity_kind

    kind = activity_kind("tool", name)
    label = ACTIVITY_KINDS[kind][1]
    if callback is not None:
        await callback(Activity(stage="tool", status="started", label=label, tool=name, kind=kind))
    outcome: ActivityOutcome = "ok"
    try:
        arguments = call.get("arguments")
        if not isinstance(arguments, dict):
            raise ExternalDataError("invalid_request", "Lookup arguments must be an object")
        result = await run_external_tool(name, arguments, session, citations, evidence_ids)
    except ExternalDataError as error:
        outcome = (
            "timeout"
            if error.kind == "timeout"
            else "unavailable"
            if error.kind in {"disabled", "circuit_open", "forbidden"}
            else "error"
        )
        result = {"error": error.message}
        logger.warning("external_tool_failed", error_kind=error.kind)
    if callback is not None:
        await callback(
            Activity(
                stage="tool", status="completed", label=label, tool=name, kind=kind, outcome=outcome
            )
        )
    return {
        "role": "tool",
        "tool_call_id": call["id"],
        "name": name,
        "content": json.dumps(result, ensure_ascii=False),
    }
