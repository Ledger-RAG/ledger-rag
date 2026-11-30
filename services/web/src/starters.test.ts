import { describe, expect, it } from "vitest";
import { exampleQuestions } from "./demo";
import {
  cutoffPresets,
  liveStarters,
  previewStarters,
  startersFor,
} from "./starters";
import { isMac, modifierLabel, shouldSubmit } from "./shortcuts";

describe("prompt starters", () => {
  it("preview starters are exactly the curated demo questions", () => {
    expect(previewStarters.map((item) => item.prompt)).toEqual(
      exampleQuestions,
    );
    expect(new Set(previewStarters.map((item) => item.id)).size).toBe(
      previewStarters.length,
    );
  });

  it("live starters are unique, bounded and categorised", () => {
    expect(startersFor(true)).toBe(liveStarters);
    expect(startersFor(false)).toBe(previewStarters);
    expect(new Set(liveStarters.map((item) => item.id)).size).toBe(
      liveStarters.length,
    );
    for (const starter of liveStarters) {
      expect(starter.prompt.length).toBeLessThanOrEqual(4000);
      expect(starter.category).not.toBe("");
    }
  });

  it("builds ISO publication cutoff presets", () => {
    const presets = cutoffPresets(new Date("2026-08-31T10:00:00Z"));
    expect(presets.map((item) => item.value)).toEqual([
      "2026-08-31",
      "2026-02-28",
      "2025-08-31",
    ]);
    expect(presets[0].label).toBe("Today (UTC)");
    for (const preset of presets)
      expect(preset.value).toMatch(/^\d{4}-\d{2}-\d{2}$/);
  });

  it("uses the UTC calendar day at timezone boundaries", () => {
    // 23:30 UTC on 30 Nov is already 1 Dec in Sydney and still 30 Nov in LA.
    expect(cutoffPresets(new Date("2026-11-30T23:30:00Z"))[0]).toEqual({
      id: "today",
      label: "Today (UTC)",
      value: "2026-11-30",
    });
    // 00:30 UTC on 1 Dec is still 30 Nov in New York but 1 Dec in UTC.
    expect(cutoffPresets(new Date("2026-12-01T00:30:00Z"))[0].value).toBe(
      "2026-12-01",
    );
    // An offset timestamp is normalised to its UTC day.
    expect(cutoffPresets(new Date("2026-12-01T01:00:00+14:00"))[0].value).toBe(
      "2026-11-30",
    );
  });
});

describe("keyboard shortcuts", () => {
  const key = (init: Partial<Parameters<typeof shouldSubmit>[0]>) => ({
    key: "Enter",
    shiftKey: false,
    metaKey: false,
    ctrlKey: false,
    ...init,
  });

  it("submits on Enter and Cmd/Ctrl+Enter but not Shift+Enter", () => {
    expect(shouldSubmit(key({}))).toBe(true);
    expect(shouldSubmit(key({ metaKey: true }))).toBe(true);
    expect(shouldSubmit(key({ ctrlKey: true }))).toBe(true);
    expect(shouldSubmit(key({ shiftKey: true }))).toBe(false);
    expect(shouldSubmit(key({ key: "a" }))).toBe(false);
  });

  it("never submits during IME composition", () => {
    expect(shouldSubmit(key({ isComposing: true, metaKey: true }))).toBe(false);
  });

  it("labels the modifier key by platform", () => {
    expect(isMac("MacIntel")).toBe(true);
    expect(modifierLabel("MacIntel")).toBe("⌘");
    expect(modifierLabel("Win32")).toBe("Ctrl");
  });
});
