import type { Calculation, Citation } from "./contracts";
import {
  finalResult,
  formatDerivation,
  formatShown,
  shownLabel,
  stepDisplays,
  stepRef,
} from "./grounding";

/**
 * - bound: the cited excerpt was returned and contains the operand's exact span.
 * - unlocated: the citation was returned but the span was not found verbatim.
 * - missing: the citation was not returned with the answer.
 */
export type OperandBinding = "bound" | "unlocated" | "missing";

export type AuditOperand =
  | {
      kind: "evidence";
      text: string;
      citationId: string | null;
      binding: OperandBinding;
    }
  | { kind: "step"; text: string; ref: string; shown: string }
  | { kind: "constant"; text: string };

export type AuditRow = {
  index: number;
  ref: string;
  op: string;
  operands: AuditOperand[];
  /** Plain text formula, e.g. `subtract(“USD 150 million” [C1], …) = USD 30 million`. */
  formula: string;
  output: string;
  unit: string;
};

export type AuditSummary = {
  rows: AuditRow[];
  evidence: number;
  bound: number;
  unlocated: number;
  missing: number;
  constants: number;
  /** True only when there is at least one evidence operand and every one is bound. */
  fullyBound: boolean;
  result: string;
  resultUnit: string;
  exact: string;
  citationIds: string[];
};

const squash = (text: string) => text.replace(/\s+/g, " ").trim().toLowerCase();

export function bindOperand(
  quote: string,
  citation: Citation | undefined,
): OperandBinding {
  if (!citation) return "missing";
  const needle = squash(quote);
  return needle && squash(citation.quote).includes(needle)
    ? "bound"
    : "unlocated";
}

/**
 * Builds the audit ledger for one calculation program. Binding is a client-side
 * span check against the returned excerpt, not a re-computation or a proof that
 * the excerpt says what the answer claims.
 */
export function auditCalculation(
  calculation: Calculation,
  citations: Citation[],
): AuditSummary {
  const shown = stepDisplays(calculation);
  const final = finalResult(calculation);
  const cited = new Set<string>();
  const counts = { bound: 0, unlocated: 0, missing: 0, constants: 0 };
  const rows = calculation.steps.map((step, position): AuditRow => {
    const operands = step.operands.map((operand): AuditOperand => {
      if (operand.kind === "evidence") {
        const text = operand.quote ?? operand.source_value ?? operand.value;
        const citationId = operand.citation_id ?? null;
        const binding = bindOperand(
          text,
          citations.find((item) => item.id === citationId),
        );
        counts[binding] += 1;
        if (citationId) cited.add(citationId);
        return { kind: "evidence", text, citationId, binding };
      }
      if (operand.kind === "step") {
        const target = operand.step ?? -1;
        const source = calculation.steps[target];
        return {
          kind: "step",
          text: operand.value,
          ref: stepRef(target),
          shown: source
            ? formatShown(source.result, shown[target])
            : operand.value,
        };
      }
      counts.constants += 1;
      return { kind: "constant", text: operand.value };
    });
    return {
      index: step.index,
      ref: stepRef(step.index),
      op: step.op,
      operands,
      formula: formatDerivation(calculation, position),
      output: formatShown(step.result, shown[position]),
      unit: shownLabel(shown[position]),
    };
  });
  const evidence = counts.bound + counts.unlocated + counts.missing;
  return {
    rows,
    evidence,
    bound: counts.bound,
    unlocated: counts.unlocated,
    missing: counts.missing,
    constants: counts.constants,
    fullyBound: evidence > 0 && counts.bound === evidence,
    result: final.text,
    resultUnit: final.label,
    exact: calculation.result,
    citationIds: [...cited].sort(
      (a, b) => Number(a.slice(1)) - Number(b.slice(1)),
    ),
  };
}

export function bindingLabel(summary: AuditSummary): string {
  if (!summary.evidence) return "No evidence operands";
  if (summary.fullyBound)
    return `${summary.bound} of ${summary.evidence} cited operands located in source`;
  const gaps = summary.unlocated + summary.missing;
  return `${summary.bound} of ${summary.evidence} cited operands located; ${gaps} could not be matched`;
}
