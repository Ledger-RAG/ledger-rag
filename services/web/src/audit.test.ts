import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { answerSchema } from "./schemas";
import { auditCalculation, bindOperand, bindingLabel } from "./audit";

const fixtures = JSON.parse(
  readFileSync(
    new URL("../../../contracts/answers.json", import.meta.url),
    "utf8",
  ),
) as Record<string, unknown>;
const answer = answerSchema.parse(fixtures.verified);
const calculation = answer.calculation!;

describe("calculation audit ledger", () => {
  it("lists each step with formula, bound operands, output and unit", () => {
    const audit = auditCalculation(calculation, answer.citations);
    expect(audit.rows).toHaveLength(calculation.steps.length);
    const first = audit.rows[0];
    expect(first.ref).toBe("#0");
    expect(first.op).toBe("subtract");
    expect(first.output).toBe("USD 30 million");
    expect(first.unit).toContain("Currency");
    expect(first.formula).toContain("subtract(");
    expect(first.operands.map((item) => item.kind)).toEqual([
      "evidence",
      "evidence",
    ]);
    const last = audit.rows.at(-1)!;
    expect(last.operands.some((item) => item.kind === "constant")).toBe(true);
    expect(last.operands.some((item) => item.kind === "step")).toBe(true);
    expect(audit.result).toBe("25%");
    expect(audit.resultUnit).toBe("Percent");
    expect(audit.exact).toBe(calculation.result);
  });

  it("binds evidence operands to the returned excerpts", () => {
    const audit = auditCalculation(calculation, answer.citations);
    expect(audit.evidence).toBeGreaterThan(0);
    expect(audit.fullyBound).toBe(true);
    expect(audit.citationIds).toEqual(["C1", "C2"]);
    expect(bindingLabel(audit)).toMatch(
      /of \d+ cited operands located in source/,
    );
  });

  it("reports operands whose citation or span cannot be found", () => {
    const missing = auditCalculation(calculation, [answer.citations[0]]);
    expect(missing.missing).toBeGreaterThan(0);
    expect(missing.fullyBound).toBe(false);
    expect(bindingLabel(missing)).toContain("could not be matched");
    const altered = auditCalculation(
      calculation,
      answer.citations.map((item) => ({ ...item, quote: "Nothing here." })),
    );
    expect(altered.unlocated).toBe(altered.evidence);
    expect(altered.fullyBound).toBe(false);
  });

  it("matches spans ignoring whitespace and case only", () => {
    const [citation] = answer.citations;
    const spaced = { ...citation, quote: "Revenue was  USD\n150   MILLION." };
    expect(bindOperand("usd 150 million", spaced)).toBe("bound");
    expect(bindOperand("USD 151 million", spaced)).toBe("unlocated");
    expect(bindOperand("USD 150 million", undefined)).toBe("missing");
    expect(bindOperand("", spaced)).toBe("unlocated");
  });
});
