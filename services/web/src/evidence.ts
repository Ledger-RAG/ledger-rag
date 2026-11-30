import type { Citation } from "./contracts";

export type EvidenceGroup = "filing" | "external";
export type EvidenceFilter = "all" | EvidenceGroup;

export function evidenceGroup(citation: Citation): EvidenceGroup {
  return citation.provenance || (citation.source_kind ?? "corpus") !== "corpus"
    ? "external"
    : "filing";
}

export const GROUP_LABELS: Record<EvidenceGroup, string> = {
  filing: "Authorized filing evidence",
  external: "External SEC / FRED evidence",
};

export function sourceBadge(citation: Citation): string {
  return citation.source_kind === "sec_xbrl"
    ? "SEC XBRL"
    : citation.source_kind === "fred"
      ? "FRED / ALFRED"
      : "Filing";
}

export function partitionCitations(
  citations: Citation[],
  filter: EvidenceFilter = "all",
): Record<EvidenceGroup, Citation[]> {
  const result: Record<EvidenceGroup, Citation[]> = {
    filing: [],
    external: [],
  };
  for (const citation of citations) {
    const group = evidenceGroup(citation);
    if (filter === "all" || filter === group) result[group].push(citation);
  }
  return result;
}

export type MetaFact = { term: string; value: string };

/**
 * Facts the wire contract actually carries for one source. Ticker, section and
 * retrieval score are not part of the Citation schema, so they are never shown.
 */
export function citationFacts(citation: Citation): MetaFact[] {
  const facts: MetaFact[] = [
    { term: "Published", value: citation.published_at },
  ];
  const p = citation.provenance;
  if (p) {
    facts.push(
      { term: "Entity", value: p.entity },
      { term: "Form", value: p.form ?? "" },
      {
        term: "Fiscal period",
        value: [p.fiscal_year, p.fiscal_period]
          .filter((v) => v != null)
          .join(" "),
      },
      { term: "Period", value: p.period_label },
      { term: "As of", value: p.as_of },
      { term: "Freshness", value: p.freshness },
    );
  } else {
    const year = /\bFY\s?(\d{4})\b/i.exec(citation.title)?.[1];
    if (year) facts.push({ term: "Fiscal year (title)", value: `FY${year}` });
  }
  return facts.filter((fact) => fact.value !== "");
}

export type TablePreview = { header: string[]; rows: string[][] };

const MAX_PREVIEW_ROWS = 8;

/**
 * Splits one Markdown table row on unescaped pipes only. `\|` is a literal pipe
 * inside a cell and is unescaped; other backslash sequences are kept verbatim.
 */
export function tableCells(line: string): string[] {
  const text = line.trim();
  const out: string[] = [];
  let cell = "";
  let closed = false;
  for (let i = 0; i < text.length; i += 1) {
    const char = text[i];
    if (char === "\\" && i + 1 < text.length) {
      const next = text[i + 1];
      cell += next === "|" ? "|" : char + next;
      i += 1;
      closed = false;
    } else if (char === "|") {
      out.push(cell.trim());
      cell = "";
      closed = true;
    } else {
      cell += char;
      closed = false;
    }
  }
  if (!closed) out.push(cell.trim());
  // A leading pipe yields an empty first cell; a trailing pipe leaves none.
  if (text.startsWith("|")) out.shift();
  return out;
}

/**
 * Detects a Markdown pipe table inside an excerpt so a table chunk reads as a
 * table. Returns undefined for prose. Bounded; extra rows are not previewed.
 */
export function tablePreview(quote: string): TablePreview | undefined {
  const lines = quote.split("\n").map((line) => line.trim());
  for (let i = 0; i + 1 < lines.length; i += 1) {
    const head = lines[i];
    const rule = lines[i + 1];
    if (
      !head?.includes("|") ||
      !rule ||
      !/^\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?$/.test(rule)
    )
      continue;
    const header = tableCells(head);
    const rows: string[][] = [];
    let ragged = false;
    for (let j = i + 2; j < lines.length && lines[j].includes("|"); j += 1) {
      const row = tableCells(lines[j]);
      // Never slice or pad: a row that does not match the header would put a
      // value under the wrong fiscal period, so the raw excerpt is shown instead.
      if (row.length !== header.length) {
        ragged = true;
        break;
      }
      rows.push(row);
      if (rows.length === MAX_PREVIEW_ROWS) break;
    }
    if (!ragged && header.length > 1 && rows.length) return { header, rows };
  }
  return undefined;
}
