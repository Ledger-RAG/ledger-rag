export type ThemePreference = "system" | "light" | "dark";
export type ResolvedTheme = "light" | "dark";

export const THEME_KEY = "ledger.theme";
export const THEME_COLORS: Record<ResolvedTheme, string> = {
  light: "#f4f5f7",
  dark: "#0b0e13",
};

type ThemeStorage = Pick<Storage, "getItem" | "setItem" | "removeItem">;

const ORDER: ThemePreference[] = ["system", "light", "dark"];

export function parseTheme(value: unknown): ThemePreference {
  return value === "light" || value === "dark" ? value : "system";
}

/** Browser storage can be absent, blocked or throw; theme is only a convenience. */
function defaultStorage(): ThemeStorage | undefined {
  try {
    return window.localStorage;
  } catch {
    return undefined;
  }
}

export function readTheme(
  storage: ThemeStorage | undefined = defaultStorage(),
): ThemePreference {
  try {
    return parseTheme(storage?.getItem(THEME_KEY));
  } catch {
    return "system";
  }
}

/**
 * Persists an explicit choice. "system" is the default and removes the key, so a
 * visitor who never picks a theme leaves nothing in storage.
 */
export function writeTheme(
  preference: ThemePreference,
  storage: ThemeStorage | undefined = defaultStorage(),
): boolean {
  try {
    if (!storage) return false;
    if (preference === "system") storage.removeItem(THEME_KEY);
    else storage.setItem(THEME_KEY, preference);
    return true;
  } catch {
    return false;
  }
}

export function nextTheme(preference: ThemePreference): ThemePreference {
  return ORDER[(ORDER.indexOf(preference) + 1) % ORDER.length];
}

export function resolveTheme(
  preference: ThemePreference,
  prefersDark: boolean,
): ResolvedTheme {
  return preference === "system"
    ? prefersDark
      ? "dark"
      : "light"
    : preference;
}

export function themeLabel(preference: ThemePreference): string {
  return preference === "system"
    ? "Auto"
    : preference === "light"
      ? "Light"
      : "Dark";
}

/**
 * Applies the preference to the document. "system" removes the attribute so the
 * `prefers-color-scheme` rules decide; explicit choices win over them.
 */
export function applyTheme(
  preference: ThemePreference,
  doc: Document = document,
): ResolvedTheme {
  const root = doc.documentElement;
  if (preference === "system") root.removeAttribute("data-theme");
  else root.setAttribute("data-theme", preference);
  let prefersDark = false;
  try {
    prefersDark = !!doc.defaultView?.matchMedia?.(
      "(prefers-color-scheme: dark)",
    ).matches;
  } catch {
    /* Keep light. */
  }
  const resolved = resolveTheme(preference, prefersDark);
  doc
    .querySelector('meta[name="theme-color"]')
    ?.setAttribute("content", THEME_COLORS[resolved]);
  return resolved;
}
