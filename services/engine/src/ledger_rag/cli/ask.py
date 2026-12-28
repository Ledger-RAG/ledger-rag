"""``ledger ask``: one question through ``RagService``, with the evidence it saw.

Single-user mode only: the principal is the one the API would authenticate from
``LEDGER_DEMO_TOKEN``, so the command reads exactly what that token reads.
"""

import argparse
import uuid

from ledger_rag.core.config import Settings
from ledger_rag.core.models import Profile, QueryRequest
from ledger_rag.core.retry import request_deadline
from ledger_rag.generation.evidence import evidence_event
from ledger_rag.generation.providers import make_provider
from ledger_rag.orchestration.service import RagService
from ledger_rag.retrieval.memory import make_retriever
from ledger_rag.security.auth import Authenticator
from ledger_rag.security.boundary import (
    BLOCKED_DETAIL,
    audit_evidence,
    audit_query,
    make_audit_logger,
    make_redactor,
    screen_evidence,
    screen_query,
    screens_responses,
)

QUOTE_PREVIEW = 400


async def run(settings: Settings, args: argparse.Namespace) -> int:
    if settings.auth_mode != "demo" or settings.demo_token is None:
        raise ValueError(
            "ask works in single-user mode only (LEDGER_AUTH_MODE=demo); with an identity "
            "provider, query the API with your own token"
        )
    if settings.retrieval_backend != "qdrant":
        raise ValueError("ask needs LEDGER_RETRIEVAL_BACKEND=qdrant and ingested documents")
    principal = await Authenticator(settings).authenticate(
        f"Bearer {settings.demo_token.get_secret_value()}"
    )
    query = QueryRequest(question=args.question, as_of=args.as_of, profile=Profile(args.profile))
    request_id = str(uuid.uuid4())
    pii, audit = make_redactor(settings), make_audit_logger(settings)
    screened = await screen_query(pii, audit, query, principal, request_id=request_id)
    if screened.blocked:
        raise ValueError(BLOCKED_DETAIL)
    query = screened.query
    retriever = make_retriever(settings)
    provider = make_provider(settings)
    service = RagService(settings, retriever, provider, pii=pii, audit=audit)
    try:
        async with request_deadline(
            settings.query_deadline_seconds, voice=query.profile == Profile.VOICE
        ):
            hits, retrieval_ms = await service.retrieve(query, principal)
            evidence = evidence_event(request_id, retrieval_ms, hits)
            if screens_responses(pii, settings):
                evidence = await screen_evidence(
                    pii, audit, evidence, principal, request_id=request_id
                )
            await audit_evidence(
                audit,
                principal,
                (citation.document_id for citation in evidence.citations),
                as_of=query.as_of,
                request_id=request_id,
                channel="cli",
            )
            answer = await service.generate(query, hits, retrieval_ms, request_id, principal)
        await audit_query(audit, principal, answer, query, request_id=request_id, channel="cli")
    except TimeoutError:
        raise ValueError(
            "Query deadline exceeded; a slow local model needs a higher "
            "LEDGER_QUERY_DEADLINE_SECONDS and LEDGER_LLM_TIMEOUT_SECONDS"
        ) from None
    finally:
        await service.close()
        await retriever.close()
        await provider.close()
    print(answer.answer)
    if answer.abstained and answer.abstention is not None:
        print(f"Abstained: {', '.join(answer.abstention.reasons) or 'no supported answer'}")
    cited = {citation.id for citation in answer.citations}
    dated_by_file = {
        hit.chunk.document_id
        for hit in hits
        if hit.chunk.metadata.get("published_basis") == "file_mtime"
    }
    print("\nEvidence (* cited by the answer):")
    for citation in evidence.citations:
        mark = "*" if citation.id in cited else " "
        note = " (file date)" if citation.document_id in dated_by_file else ""
        quote = " ".join(citation.quote.split())
        if len(quote) > QUOTE_PREVIEW:
            quote = f"{quote[:QUOTE_PREVIEW]}..."
        print(f"{mark}[{citation.id}] {citation.title}")
        print(f"     {citation.document_id}, published {citation.published_at}{note}")
        print(f"     {quote}")
    if not evidence.citations:
        print("  none retrieved")
    return 0
