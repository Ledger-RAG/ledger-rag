"""List document uploads that were interrupted, and settle the ones that can be settled.

An upload that failed for good (a killed process, a long Qdrant outage) leaves only its
own document hidden or on its previous version; everything else keeps being served. The
usual repair is to send the same upload again. This script is for when that is not
possible at once: it publishes versions whose chunks were all stored, deletes leftovers
beside a version that is still served, and names the documents that must be sent again.
Each document is settled on its own; one that fails is logged and stays on the list.

It is safe while the API is running and needs no restart afterwards. An upload that is
running at that moment is listed too; settling can make it fail with a conflict, and it
must then be sent again. Without ``--confirm-reconciled`` it only reports. It reads the
same ``LEDGER_*`` settings as the API (run it through ``ledgerctl run``) and exits with
1 while interrupted uploads remain, or 2 when the collection cannot be used.
"""

import argparse
import asyncio

from ledger_rag.core.config import get_settings
from ledger_rag.retrieval.qdrant import QdrantRetriever, RetrievalError


async def release(*, confirmed: bool) -> int:
    settings = get_settings()
    store = QdrantRetriever(settings)
    try:
        if confirmed:
            writes = await store.finish_interrupted_writes()
        else:
            writes = await store.interrupted_writes()
    except RetrievalError as exc:
        print(f"error: {exc}")
        return 2
    finally:
        await store.close()
    for write in writes:
        if write.complete and confirmed:
            state = "complete, but publishing it failed (see the log); run this again"
        elif write.complete:
            state = "complete but not published; --confirm-reconciled publishes it"
        elif write.served:
            state = "previous version still served; send the upload again to replace it"
        else:
            state = "hidden from every search; send the upload again or delete the document"
        print(f"tenant {write.tenant_id!r} document {write.document_id!r}: {state}")
    print(f"{len(writes)} interrupted upload(s) in collection {settings.qdrant_collection!r}")
    return 1 if writes else 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--confirm-reconciled",
        action="store_true",
        help="settle the interrupted uploads instead of only listing them",
    )
    raise SystemExit(asyncio.run(release(confirmed=parser.parse_args().confirm_reconciled)))


if __name__ == "__main__":
    main()
