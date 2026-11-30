import { createElement } from "react";
import { describe, expect, it, vi } from "vitest";
import { SectionBoundary } from "./components/ErrorBoundary";

describe("SectionBoundary", () => {
  it("renders its fallback instead of failing the whole workspace", () => {
    // A lazy chunk removed by a deploy rejects during render; only that section fails.
    const fallback = createElement("p", null, "plain answer");
    const child = createElement("span", null, "formatted");
    const boundary = new SectionBoundary({ children: child, fallback });
    expect(boundary.render()).toBe(child);
    boundary.state = SectionBoundary.getDerivedStateFromError();
    expect(boundary.render()).toBe(fallback);
    const log = vi.spyOn(console, "error").mockImplementation(() => {});
    boundary.componentDidCatch();
    expect(log).toHaveBeenCalledWith(
      "Ledger interface section failed to render.",
    );
    log.mockRestore();
  });
});
