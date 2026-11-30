import { useMemo } from "react";
import {
  Calculator,
  Check,
  Compass,
  FileSearch,
  Layers,
  PenLine,
  ShieldCheck,
  Sparkles,
  TriangleAlert,
  type LucideIcon,
} from "lucide-react";
import type { Turn } from "../contracts";
import {
  pipeline,
  STATE_TEXT,
  type PipelineStageId,
  type PipelineState,
} from "../pipeline";

const ICONS: Record<PipelineStageId, LucideIcon> = {
  planning: Compass,
  retrieval: FileSearch,
  reranking: Layers,
  grading: PenLine,
  generation: Sparkles,
  tools: Calculator,
  verification: ShieldCheck,
};

function Marker({ id, state }: { id: PipelineStageId; state: PipelineState }) {
  const Icon = ICONS[id];
  if (state === "done") return <Check size={13} />;
  if (state === "attention" || state === "stopped")
    return <TriangleAlert size={13} />;
  return <Icon size={13} />;
}

/**
 * Seven-stage research rail driven only by activity events the server sent.
 * A stage that never reported is "not reported", never shown as completed.
 */
export function PipelineRail({ turn }: { turn: Turn }) {
  const stages = useMemo(
    () => pipeline(turn.activities, turn.status),
    [turn.activities, turn.status],
  );
  const caption = turn.demo
    ? "Example rail · nothing was executed"
    : turn.status === "pending"
      ? "Live execution"
      : "Execution pipeline";
  return (
    <div className="pipeline" data-status={turn.status}>
      <div className="pipeline-caption">{caption}</div>
      <ol className="pipeline-stages" aria-label="Execution pipeline">
        {stages.map((stage) => (
          <li
            key={stage.id}
            className={`pipe-stage ${stage.state}`}
            data-stage={stage.id}
            data-state={stage.state}
            aria-current={stage.state === "active" ? "step" : undefined}
          >
            <span className="pipe-node" aria-hidden="true">
              <Marker id={stage.id} state={stage.state} />
            </span>
            <span className="pipe-text">
              <span className="pipe-label">{stage.label}</span>
              <span className="pipe-state">
                {STATE_TEXT[stage.state]}
                {stage.operations > 1 && (
                  <span className="pipe-count"> ×{stage.operations}</span>
                )}
              </span>
            </span>
          </li>
        ))}
      </ol>
    </div>
  );
}
