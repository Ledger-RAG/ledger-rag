"""Table normalization shared by the native parsers.

SEC filings render one logical cell as several HTML cells (``$`` | ``1,234`` | ``)``),
spread multi-row headers over several ``<tr>`` and pad with empty spacer columns. This
module rebuilds a rectangular table with one flattened header row from such a grid.
"""

import re
from collections.abc import Sequence

from ledger_rag.ingestion.parsers.model import Table, clean

_NUMBER = re.compile(r"^[(\[]?[$€£¥]?\s*[-–—]?\s*\d[\d,]*(?:\.\d+)?\s*%?[)\]]?$")
_YEAR = re.compile(r"^(?:19|20)\d{2}$")
_PREFIX = re.compile(r"^[$€£¥(]$")
_SUFFIX = re.compile(r"^[)%\]]+$")
_DASH = re.compile(r"^[–—-]$")


def is_value(cell: str) -> bool:
    """A data value (number, percentage, dash placeholder), as opposed to a label."""
    text = clean(cell)
    if _YEAR.fullmatch(text):
        return False
    return bool(_NUMBER.fullmatch(text) or _DASH.fullmatch(text))


def merge_symbols(row: Sequence[str]) -> list[str]:
    """Join ``$``/``(`` prefixes and ``)``/``%`` suffixes into the neighbouring value."""
    merged: list[str] = []
    carry = ""
    for cell in row:
        text = clean(cell)
        if _PREFIX.fullmatch(text):
            carry += text
            merged.append("")
            continue
        if _SUFFIX.fullmatch(text) and merged:
            index = max(i for i, c in enumerate(merged) if c) if any(merged) else None
            if index is not None:
                merged[index] += text
            merged.append("")
            continue
        if text and carry.endswith("$") and text.startswith("("):
            text = "($" + text[1:]  # accounting negative: ($12.0), not $(12.0)
            carry = carry[:-1]
        merged.append(carry + text if text else "")
        if text:
            carry = ""
    return merged


def _pad(rows: list[list[str]], width: int) -> list[list[str]]:
    return [r + [""] * (width - len(r)) for r in rows]


def _join_header(rows: list[list[str]], width: int) -> list[str]:
    padded = _pad(rows, width)
    return [" ".join(dict.fromkeys(filter(None, (r[i] for r in padded)))) for i in range(width)]


def _compact(row: list[str]) -> list[str]:
    """Label, then the values with SEC spacer cells removed."""
    label, *cells = row
    return [label, *[c for c in cells if c]]


def _aligned(rows: list[list[str]], header_rows: int) -> list[list[str]]:
    width = max(len(r) for r in rows)
    padded = _pad(rows, width)
    header = _join_header(padded[:header_rows], width)
    combined = [header, *padded[header_rows:]]
    # Spacer and spanning-header columns carry no values; the label column always stays.
    keep = [0, *[i for i in range(1, width) if any(r[i] for r in combined[1:])]]
    return [[r[i] for i in keep] for r in combined]


def _compacted(rows: list[list[str]], header_rows: int) -> list[list[str]] | None:
    """Spacer-free layout when every data row has the same number of cells as the header."""
    compact = [_compact(r) for r in rows]
    width = max(len(r) for r in compact[:header_rows])
    body = [r for r in compact[header_rows:] if len(r) > 1]
    if not body or any(len(r) != width for r in body):
        return None
    combined = [_join_header(compact[:header_rows], width)]
    combined.extend(_pad(compact[header_rows:], width))
    return combined


def normalize_table(
    grid: Sequence[Sequence[str]], *, header_rows: int | None = None, caption: str | None = None
) -> Table | None:
    """Rectangular ``Table`` from raw cells, or ``None`` when the grid has no content.

    ``header_rows`` is the number of leading header rows when the source marks them
    (``<thead>``/``<th>``); otherwise leading rows without a single numeric value are
    the header (at least one). Multi-row headers are joined per column.
    """
    rows = [merge_symbols(r) for r in grid]
    rows = [r for r in rows if any(r)]
    if not rows:
        return None
    if header_rows is None:
        header_rows = 0
        for row in rows:
            if header_rows < len(rows) - 1 and not any(is_value(c) for c in row):
                header_rows += 1
            else:
                break
    header_rows = min(max(header_rows, 1), len(rows))
    combined = _compacted(rows, header_rows) or _aligned(rows, header_rows)
    header, body = combined[0], [r for r in combined[1:] if any(r)]
    return Table(header=tuple(header), rows=tuple(tuple(r) for r in body), caption=caption)
