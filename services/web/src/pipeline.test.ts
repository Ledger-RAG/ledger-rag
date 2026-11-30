import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { activitySchema } from "./schemas";
import type { Activity } from "./contracts";
import { pipeline, STATE_TEXT, stageOf } from "./pipeline";

const fixtures = JSON.parse(
  readFileSync(
    new URL("../../../contracts/answers.json", import.meta.url),
    "utf8",
  ),
) as { activities: Record<string, unknown[]> };
const verified = fixtures.activities.verified.map((item) =>
  activitySchema.parse(item),
);
const external = fixtures.activities.external.map((item) =>
  activitySchema.parse(item),
);
const states = (
  activities: Activity[],
  status: Parameters<typeof pipeline>[1],
) =>
  Object.fromEntries(
    pipeline(activities, status).map((stage) => [stage.id, stage.state]),
  );

describe("execution pipeline rail", () => {
  it("maps every wire activity kind to a stage", () => {
    for (const activity of [...verified, ...external])
      expect(stageOf(activity), activity.label).toBeDefined();
    expect(stageOf({ stage: "generation" })).toBe("generation");
    expect(stageOf({ stage: "tool", tool: "search_evidence" })).toBe(
      "retrieval",
    );
    expect(stageOf({ stage: "tool", kind: "macro_series_lookup" })).toBe(
      "tools",
    );
    expect(
      stageOf({ stage: "validation", kind: "grounding_verification" }),
    ).toBe("verification");
  });

  it("recognises new reranking and grading stages by name", () => {
    expect(stageOf({ stage: "reranking" })).toBe("reranking");
    expect(stageOf({ stage: "retrieval", label: "Reranking evidence" })).toBe(
      "reranking",
    );
    expect(stageOf({ stage: "grading" })).toBe("grading");
    expect(stageOf({ stage: "refine_query" })).toBe("grading");
    expect(stageOf({ stage: "something_new" })).toBeUndefined();
  });

  it("marks stages with no event as not reported on a finished turn", () => {
    expect(states(verified, "complete")).toEqual({
      planning: "done",
      retrieval: "done",
      reranking: "unreported",
      grading: "unreported",
      generation: "done",
      tools: "done",
      verification: "done",
    });
  });

  it("shows the live stage as active and later stages as waiting", () => {
    const partial = verified.slice(0, 3);
    expect(states(partial, "pending")).toEqual({
      planning: "active",
      retrieval: "done",
      reranking: "pending",
      grading: "pending",
      generation: "pending",
      tools: "pending",
      verification: "pending",
    });
    expect(states([], "pending").planning).toBe("pending");
  });

  it("does not claim progress after a stop or an error", () => {
    expect(states(verified.slice(0, 3), "cancelled").planning).toBe("stopped");
    expect(states(verified.slice(0, 3), "error").planning).toBe("stopped");
  });

  it("flags a completed lookup that did not succeed", () => {
    const failed = external.map((item) =>
      item.outcome === "ok" ? { ...item, outcome: "timeout" as const } : item,
    );
    expect(states(failed, "complete").tools).toBe("attention");
  });

  it("counts repeated operations in a refine loop", () => {
    const generation = pipeline(verified, "complete").find(
      (stage) => stage.id === "generation",
    );
    expect(generation?.operations).toBe(2);
  });

  it("does not label ordinary generation as grading or refining", () => {
    const stages = pipeline(
      verified.filter((item) => item.stage === "generation"),
      "complete",
    );
    const ids = Object.fromEntries(stages.map((s) => [s.id, s]));
    expect(ids.generation.label).toBe("Generation");
    expect(ids.grading.label).toBe("Grading / Refining");
    expect(ids.grading.operations).toBe(0);
  });

  it("words unreported stages as not reported, never not used", () => {
    expect(STATE_TEXT.unreported).toBe("not reported");
    expect(Object.values(STATE_TEXT)).not.toContain("not used");
  });
});
