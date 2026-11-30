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

function cells(line: string): string[] {
  return line
    .trim()
    .replace(/^\||\|$/g, "")
    .split("|")
    .map((cell) => cell.trim());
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
    const header = cells(head);
    const rows: string[][] = [];
    for (let j = i + 2; j < lines.length && lines[j].includes("|"); j += 1) {
      rows.push(cells(lines[j]));
      if (rows.length === MAX_PREVIEW_ROWS) break;
    }
    if (header.length > 1 && rows.length)
      return { header, rows: rows.map((row) => row.slice(0, header.length)) };
  }
  return undefined;
}
