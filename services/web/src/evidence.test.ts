import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { answerSchema } from "./schemas";
import type { Citation } from "./contracts";
import {
  citationFacts,
  evidenceGroup,
  partitionCitations,
  sourceBadge,
  tableCells,
  tablePreview,
} from "./evidence";

const fixtures = JSON.parse(
  readFileSync(
    new URL("../../../contracts/answers.json", import.meta.url),
    "utf8",
  ),
) as Record<string, unknown>;
const filing = answerSchema.parse(fixtures.verified).citations[0];
const external = answerSchema
  .parse(fixtures.external)
  .citations.filter((item) => item.provenance);

describe("evidence separation", () => {
  it("separates authorized filings from external SEC and FRED evidence", () => {
    expect(external.length).toBeGreaterThan(0);
    const all: Citation[] = [filing, ...external];
    const groups = partitionCitations(all);
    expect(groups.filing).toEqual([filing]);
    expect(groups.external).toEqual(external);
    expect(evidenceGroup(filing)).toBe("filing");
    expect(evidenceGroup(external[0])).toBe("external");
    expect(partitionCitations(all, "external").filing).toEqual([]);
    expect(partitionCitations(all, "filing").external).toEqual([]);
  });

  it("labels the source kind", () => {
    expect(sourceBadge(filing)).toBe("Filing");
    expect(
      external.map(sourceBadge).every((item) => /SEC XBRL|FRED/.test(item)),
    ).toBe(true);
  });

  it("shows only facts the wire contract carries", () => {
    const facts = Object.fromEntries(
      citationFacts(filing).map((fact) => [fact.term, fact.value]),
    );
    expect(facts.Published).toBe(filing.published_at);
    expect(Object.keys(facts)).not.toContain("Ticker");
    expect(Object.keys(facts)).not.toContain("Score");
    const ext = Object.fromEntries(
      citationFacts(external[0]).map((fact) => [fact.term, fact.value]),
    );
    expect(ext.Entity).toBe(external[0].provenance!.entity);
    expect(ext["As of"]).toBe(external[0].provenance!.as_of);
  });

  it("reads a fiscal year from a title only when present", () => {
    const titled = { ...filing, title: "Aurora Devices · FY2025" };
    expect(citationFacts(titled)).toContainEqual({
      term: "Fiscal year (title)",
      value: "FY2025",
    });
    expect(
      citationFacts({ ...filing, title: "Annual report" }).map((f) => f.term),
    ).not.toContain("Fiscal year (title)");
  });
});

describe("table preview", () => {
  const table = [
    "Segment results",
    "| Segment | FY2025 | FY2024 |",
    "| --- | ---: | ---: |",
    "| Devices | 150 | 120 |",
    "| Services | 30 | 25 |",
    "",
    "Totals are in USD million.",
  ].join("\n");

  it("extracts a pipe table from an excerpt", () => {
    expect(tablePreview(table)).toEqual({
      header: ["Segment", "FY2025", "FY2024"],
      rows: [
        ["Devices", "150", "120"],
        ["Services", "30", "25"],
      ],
    });
  });

  it("keeps escaped pipes inside a cell instead of shifting columns", () => {
    expect(tableCells("| Products \\| services | 120 | 150 |")).toEqual([
      "Products | services",
      "120",
      "150",
    ]);
    const quote = [
      "| Segment | FY2025 | FY2024 |",
      "| --- | --- | --- |",
      "| Products \\| services | 150 | 120 |",
      "| a \\| b \\| c | 1 | 2 |",
    ].join("\n");
    expect(tablePreview(quote)).toEqual({
      header: ["Segment", "FY2025", "FY2024"],
      rows: [
        ["Products | services", "150", "120"],
        ["a | b | c", "1", "2"],
      ],
    });
  });

  it("parses rows with and without outer pipes and empty cells", () => {
    expect(tableCells("a | b")).toEqual(["a", "b"]);
    expect(tableCells("| a | |")).toEqual(["a", ""]);
    expect(tableCells("| a \\")).toEqual(["a \\"]);
  });

  it("declines the preview when a row does not match the header width", () => {
    const head = ["| Segment | FY2025 | FY2024 |", "| --- | --- | --- |"];
    expect(tablePreview([...head, "| Devices | 150 |"].join("\n"))).toBe(
      undefined,
    );
    expect(
      tablePreview([...head, "| Devices | 150 | 120 | 99 |"].join("\n")),
    ).toBe(undefined);
    expect(
      tablePreview(
        [...head, "| Devices | 150 | 120 |", "| Services | 30 |"].join("\n"),
      ),
    ).toBe(undefined);
  });

  it("ignores prose and pipes without a rule row", () => {
    expect(tablePreview("Revenue rose 25 percent.")).toBeUndefined();
    expect(tablePreview("a | b\nc | d")).toBeUndefined();
    expect(tablePreview("")).toBeUndefined();
  });

  it("bounds the preview size", () => {
    const rows = Array.from({ length: 30 }, (_, i) => `| r${i} | ${i} |`);
    const big = ["| a | b |", "| - - | - - |", ...rows].join("\n");
    expect(tablePreview(big)).toBeUndefined();
    const ok = ["| a | b |", "| --- | --- |", ...rows].join("\n");
    expect(tablePreview(ok)?.rows).toHaveLength(8);
  });
});
