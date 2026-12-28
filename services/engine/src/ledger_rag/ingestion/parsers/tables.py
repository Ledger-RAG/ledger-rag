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


def _spanned(row: list[str]) -> bool:
    """A label repeated over neighbouring value columns, i.e. a spanning header."""
    return any(a and a == b for a, b in zip(row[1:], row[2:], strict=False))


def _extends_header(rows: list[list[str]], index: int, used: list[int], marked: bool) -> bool:
    """Whether ``rows[index]`` is a further header row below ``rows[index - 1]``.

    A header row holds no value and completes an incomplete one above it. When the source
    marks its header rows (``marked``), only the unmarked sub-header under a spanning
    label is added: DOCX and XLSX flag the first header row only.
    """
    above, row = rows[index - 1], rows[index]
    if any(is_value(c) for c in (*above, *row)):
        return False
    if marked:
        return _spanned(above) and not row[0]
    incomplete = _spanned(above) or any(not above[i] for i in used if i)
    return incomplete or (not row[0] and not above[0])


def _aligned(rows: list[list[str]], header_rows: int) -> list[list[str]]:
    width = max(len(r) for r in rows)
    padded = _pad(rows, width)
    header = _join_header(padded[:header_rows], width)
    body = padded[header_rows:]
    valued = [i for i in range(width) if i == 0 or any(r[i] for r in body)]
    covered = {r[i] for r in padded[:header_rows] for i in valued}
    # Spacer and spanning-header columns are dropped; header text found nowhere else stays.
    keep = [
        i
        for i in range(width)
        if i in valued or any(r[i] and r[i] not in covered for r in padded[:header_rows])
    ]
    return [[r[i] for i in keep] for r in [header, *body]]


def _compacted(rows: list[list[str]], header_rows: int) -> list[list[str]] | None:
    """Spacer-free layout when every data row has the same number of cells as the header."""
    compact = [_compact(r) for r in rows]
    width = max(len(r) for r in compact[:header_rows])
    # A shorter header row would shift its labels left onto other columns.
    if any(1 < len(r) < width for r in compact[:header_rows]):
        return None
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
    (``<thead>``/``<th>``); otherwise the first row, plus up to two rows that complete it.
    Multi-row headers are joined per column.
    """
    rows = [merge_symbols(r) for r in grid]
    rows = [r for r in rows if any(r)]
    if not rows:
        return None
    width = max(len(r) for r in rows)
    padded = _pad(rows, width)
    used = [i for i in range(width) if any(r[i] for r in padded)]
    marked = header_rows is not None
    limit = len(rows) - 1 if marked else min(3, len(rows) - 1)
    header_rows = min(max(header_rows or 1, 1), len(rows))
    while header_rows < limit and _extends_header(padded, header_rows, used, marked):
        header_rows += 1
    combined = _compacted(rows, header_rows) or _aligned(rows, header_rows)
    header, body = combined[0], [r for r in combined[1:] if any(r)]
    return Table(header=tuple(header), rows=tuple(tuple(r) for r in body), caption=caption)
