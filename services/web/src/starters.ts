import { exampleQuestions } from "./demo";

export type Starter = {
  id: string;
  category: string;
  /** Text sent (preview) or inserted into the composer (live). */
  prompt: string;
};

/**
 * Preview starters must be the exact curated questions the offline demo can
 * answer; anything else would only explain the preview limit.
 */
const PREVIEW_CATEGORIES = [
  "Performance",
  "Liquidity",
  "Calculation",
  "Guardrail",
  "External evidence",
];

export const previewStarters: Starter[] = exampleQuestions.map(
  (prompt, index) => ({
    id: `preview-${index}`,
    category: PREVIEW_CATEGORIES[index] ?? "Research",
    prompt,
  }),
);

/**
 * Live starters are templates for the analyst to complete. Clicking one fills the
 * composer; it never submits an unfinished question.
 */
export const liveStarters: Starter[] = [
  {
    id: "live-growth",
    category: "Performance",
    prompt:
      "Compare the company's revenue and operating margin between FY2024 and FY2025.",
  },
  {
    id: "live-liquidity",
    category: "Liquidity",
    prompt:
      "How did cash, total debt and net debt change between the last two fiscal year-ends?",
  },
  {
    id: "live-calc",
    category: "Calculation",
    prompt:
      "Show the calculation for year-over-year revenue growth, with each input cited.",
  },
  {
    id: "live-segments",
    category: "Mix",
    prompt:
      "Which segment contributed most to the change in revenue, and what did the filing say drove it?",
  },
  {
    id: "live-external",
    category: "External evidence",
    prompt:
      "Compare reported revenue in SEC XBRL company facts with the figure in our filing.",
  },
];

export function startersFor(live: boolean): Starter[] {
  return live ? liveStarters : previewStarters;
}

/** Publication-date presets for the cutoff filter. Dates are UTC, ISO `YYYY-MM-DD`. */
export type CutoffPreset = { id: string; label: string; value: string };

function isoDay(date: Date): string {
  return date.toISOString().slice(0, 10);
}

export function cutoffPresets(now: Date = new Date()): CutoffPreset[] {
  const back = (months: number) => {
    // Clamp the day so 31 August minus six months is 28 February, not 3 March.
    const target = new Date(
      Date.UTC(now.getUTCFullYear(), now.getUTCMonth() - months, 1),
    );
    const lastDay = new Date(
      Date.UTC(target.getUTCFullYear(), target.getUTCMonth() + 1, 0),
    ).getUTCDate();
    target.setUTCDate(Math.min(now.getUTCDate(), lastDay));
    return isoDay(target);
  };
  return [
    { id: "today", label: "Today (UTC)", value: isoDay(now) },
    { id: "6m", label: "6 months ago", value: back(6) },
    { id: "12m", label: "12 months ago", value: back(12) },
  ];
}
