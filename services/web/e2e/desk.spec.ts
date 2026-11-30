import AxeBuilder from "@axe-core/playwright";
import { expect, test, type Page } from "@playwright/test";

const ask = (page: Page) =>
  page.getByRole("textbox", { name: "Ask a financial research question" });
const noOverflow = (page: Page) =>
  page.evaluate(() => document.documentElement.scrollWidth <= innerWidth);

test("theme toggle persists an explicit choice and stays accessible in dark", async ({
  page,
}) => {
  await page.emulateMedia({ reducedMotion: "reduce" });
  await page.goto("/");
  const toggle = page.locator(".theme-toggle");
  await expect(toggle).toHaveAttribute("data-theme-preference", "system");
  await toggle.click();
  await expect(toggle).toHaveAttribute("data-theme-preference", "light");
  await toggle.click();
  await expect(toggle).toHaveAttribute("data-theme-preference", "dark");
  await expect(page.locator("html")).toHaveAttribute("data-theme", "dark");
  expect(await page.evaluate(() => localStorage.getItem("ledger.theme"))).toBe(
    "dark",
  );
  await page.reload();
  await expect(page.locator("html")).toHaveAttribute("data-theme", "dark");
  await page
    .getByRole("button", {
      name: "Show the calculation for Aurora's revenue growth.",
    })
    .click();
  const turn = page.locator(".turn").last();
  await turn.locator("details.calc-trace summary").click();
  await turn.getByRole("button", { name: /Numeric verification/ }).click();
  await turn
    .getByRole("button", { name: /View citation C1/ })
    .first()
    .click();
  const results = await new AxeBuilder({ page })
    .withTags(["wcag2a", "wcag2aa", "wcag21aa"])
    .analyze();
  expect(results.violations).toEqual([]);
  expect(await noOverflow(page)).toBe(true);
  if (await page.getByRole("dialog").isVisible())
    await page.keyboard.press("Escape");
  await toggle.click();
  expect(await page.evaluate(() => localStorage.getItem("ledger.theme"))).toBe(
    null,
  );
});

test("follows the operating system theme when nothing is chosen", async ({
  page,
}) => {
  await page.emulateMedia({ colorScheme: "dark", reducedMotion: "reduce" });
  await page.goto("/");
  await expect(page.locator("html")).not.toHaveAttribute("data-theme", /.+/);
  const bg = await page.evaluate(
    () => getComputedStyle(document.body).backgroundColor,
  );
  expect(bg).toBe("rgb(11, 14, 19)");
  const results = await new AxeBuilder({ page })
    .withTags(["wcag2a", "wcag2aa", "wcag21aa"])
    .analyze();
  expect(results.violations).toEqual([]);
});

test("theme storage failure does not break the app", async ({ page }) => {
  await page.addInitScript(() => {
    Object.defineProperty(window, "localStorage", {
      get() {
        throw new Error("blocked");
      },
    });
  });
  await page.goto("/");
  await page.locator(".theme-toggle").click();
  await expect(page.locator("html")).toHaveAttribute("data-theme", "light");
  await expect(ask(page)).toBeVisible();
});

test("starter prompts, pipeline rail and audit ledger work in the preview", async ({
  page,
}) => {
  await page.goto("/");
  if (await page.getByRole("button", { name: "Open navigation" }).isVisible())
    await page.getByRole("button", { name: "Open navigation" }).click();
  await page.getByRole("button", { name: "New research", exact: true }).click();
  const starters = page.getByRole("group", { name: "Starter questions" });
  await expect(starters.getByRole("button")).toHaveCount(5);
  await starters
    .getByRole("button", { name: /Show the calculation for Aurora/ })
    .click();
  const turn = page.locator(".turn").last();
  const rail = turn.getByRole("list", { name: "Execution pipeline" });
  await expect(rail.locator("li")).toHaveCount(7);
  await expect(rail.locator('[data-stage="planning"]')).toHaveAttribute(
    "data-state",
    "done",
  );
  await expect(rail.locator('[data-stage="reranking"]')).toHaveAttribute(
    "data-state",
    "unreported",
  );
  await expect(rail.locator('[data-stage="reranking"]')).toContainText(
    "not reported",
  );
  await expect(rail.locator('[data-stage="generation"]')).toContainText(
    "Generation",
  );
  await expect(rail).not.toContainText("not used");
  await expect(turn.locator(".pipeline-caption")).toContainText(
    "nothing was executed",
  );
  await turn.locator("details.calc-trace summary").click();
  await expect(turn.locator(".audit-banner.ok")).toContainText(
    "cited operands located in source",
  );
  await expect(turn.locator(".calc-sources")).toContainText("C1");
  await expect(turn.locator(".calc-final")).toContainText("25%");
});

test("clicking a citation focuses its source card and Escape closes the selection", async ({
  page,
  isMobile,
}) => {
  await page.goto("/");
  await page
    .getByRole("button", {
      name: "Show recorded SEC and FRED point-in-time evidence.",
    })
    .click();
  const turn = page.locator(".turn").last();
  await turn
    .getByRole("button", { name: /View citation C2:/ })
    .first()
    .click();
  const context = isMobile
    ? page.getByRole("dialog", { name: "Research context" })
    : page.getByRole("complementary", { name: "Research context" });
  await expect(
    context.getByRole("region", { name: "Authorized filing evidence" }),
  ).toHaveCount(0);
  await expect(
    context.getByRole("region", { name: "External SEC / FRED evidence" }),
  ).toBeVisible();
  const card = context.locator('[data-citation="C2"]');
  await expect(card).toHaveClass(/selected/);
  await expect(card.getByRole("list", { name: "" })).toHaveCount(0);
  await expect(card.getByLabel("Source metadata")).toContainText("As of");
  await expect(
    turn.locator(".citation-inline.active", { hasText: "2" }).first(),
  ).toBeVisible();
  if (isMobile) {
    await page.keyboard.press("Escape");
    await expect(page.getByRole("dialog")).toHaveCount(0);
  } else {
    await card.getByRole("button").first().focus();
    await page.keyboard.press("Escape");
    await expect(turn.locator(".citation-inline.active")).toHaveCount(0);
  }
});

test("Cmd or Ctrl+Enter submits live and filing presets set the cutoff", async ({
  page,
  isMobile,
}) => {
  const requests: Record<string, unknown>[] = [];
  await page.route("**/v1/query/stream", async (route) => {
    requests.push(route.request().postDataJSON());
    await route.fulfill({
      status: 401,
      contentType: "application/json",
      body: JSON.stringify({ detail: "nope" }),
    });
  });
  await page.goto("/");
  await page
    .getByRole("button", { name: "Design preview", exact: true })
    .click();
  await page
    .getByLabel("Ledger access token", { exact: true })
    .fill("t".repeat(12));
  await page.getByRole("button", { name: "Connect & start fresh" }).click();
  const starters = page.getByRole("group", { name: "Starter questions" });
  await starters.getByRole("button", { name: /net debt/ }).click();
  await expect(ask(page)).toHaveValue(/net debt/);
  expect(requests).toHaveLength(0);
  const presets = page.getByRole("group", {
    name: "Publication cutoff presets",
  });
  await presets.getByRole("button", { name: "12 months ago" }).click();
  await expect(
    presets.getByRole("button", { name: "12 months ago" }),
  ).toHaveAttribute("aria-pressed", "true");
  await ask(page).focus();
  await page.keyboard.press(isMobile ? "Control+Enter" : "ControlOrMeta+Enter");
  await expect.poll(() => requests.length).toBe(1);
  expect(requests[0].as_of).toMatch(/^\d{4}-\d{2}-\d{2}$/);
  expect(requests[0].profile).toBe("chat");
});

test("layout has no horizontal overflow at narrow widths", async ({ page }) => {
  for (const width of [320, 390, 768, 1024, 1280]) {
    await page.setViewportSize({ width, height: 800 });
    await page.goto("/");
    await page
      .getByRole("button", {
        name: "Show the calculation for Aurora's revenue growth.",
      })
      .click();
    const turn = page.locator(".turn").last();
    await turn.locator("details.calc-trace summary").click();
    expect(await noOverflow(page), `overflow at ${width}px`).toBe(true);
  }
});
