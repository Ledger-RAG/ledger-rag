import type { Activity } from "./contracts";
import { timeline } from "./grounding";

export type PipelineStageId =
  | "planning"
  | "retrieval"
  | "reranking"
  | "grading"
  | "generation"
  | "tools"
  | "verification";

export type PipelineState =
  "pending" | "active" | "done" | "unreported" | "attention" | "stopped";

export type PipelineStage = {
  id: PipelineStageId;
  label: string;
  state: PipelineState;
  /** Distinct operations folded into this stage (a refine loop can repeat). */
  operations: number;
};

export const PIPELINE_STAGES: { id: PipelineStageId; label: string }[] = [
  { id: "planning", label: "Planning" },
  { id: "retrieval", label: "Retrieval" },
  { id: "reranking", label: "Reranking" },
  { id: "grading", label: "Grading / Refining" },
  { id: "generation", label: "Generation" },
  { id: "tools", label: "Tools / Calculation" },
  { id: "verification", label: "Verification" },
];

/** What the rail needs from an activity. Wider than the validated wire enum on purpose. */
export type StageSource = {
  stage: string;
  kind?: string | null;
  tool?: string | null;
  label?: string | null;
};

const BY_STAGE: Record<string, PipelineStageId> = {
  planning: "planning",
  retrieval: "retrieval",
  generation: "generation",
  tool: "tools",
  validation: "verification",
};

/**
 * Maps one activity to a rail stage, or undefined when it is not recognised.
 * Ordinary `generation` activity is the Generation stage; grading and refining
 * are optional and only matched by name. Newer servers may add such a stage; they are matched by name
 * so the rail lights up without a client release, and unknown stages are ignored
 * (they still appear in the full activity list).
 */
export function stageOf(source: StageSource): PipelineStageId | undefined {
  const named = `${source.stage} ${source.kind ?? ""}`;
  if (/rerank/i.test(named)) return "reranking";
  if (/\b(grad|refin)/i.test(named.replaceAll("_", " "))) return "grading";
  if (source.stage === "retrieval" && /rerank/i.test(source.label ?? ""))
    return "reranking";
  if (source.tool === "search_evidence" || source.kind === "evidence_search")
    return "retrieval";
  if (
    source.kind === "grounding_verification" ||
    source.kind === "citation_validation"
  )
    return "verification";
  return BY_STAGE[source.stage];
}

type TurnStatus = "pending" | "complete" | "error" | "cancelled";

/**
 * Projects server activity events onto the seven-stage research rail. Only events
 * that were actually received set a stage; nothing is simulated.
 */
export function pipeline(
  activities: Activity[],
  status: TurnStatus,
): PipelineStage[] {
  const rows = timeline(activities);
  return PIPELINE_STAGES.map(({ id, label }) => {
    const mine = rows.filter((row) => stageOf(row) === id);
    const running = mine.some((row) => !row.done);
    const flagged = mine.some(
      (row) => row.done && row.outcome != null && row.outcome !== "ok",
    );
    let state: PipelineState;
    if (!mine.length) state = status === "complete" ? "unreported" : "pending";
    else if (running)
      state =
        status === "pending"
          ? "active"
          : status === "complete"
            ? "attention"
            : "stopped";
    else state = flagged ? "attention" : "done";
    return { id, label, state, operations: mine.length };
  });
}

export const STATE_TEXT: Record<PipelineState, string> = {
  pending: "waiting",
  active: "in progress",
  done: "done",
  // The wire contract does not say a stage was skipped, only that no event for
  // it arrived, so the rail never claims the stage was "not used".
  unreported: "not reported",
  attention: "needs attention",
  stopped: "stopped",
};
