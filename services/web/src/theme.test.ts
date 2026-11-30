import { describe, expect, it } from "vitest";
import {
  THEME_KEY,
  nextTheme,
  parseTheme,
  readTheme,
  resolveTheme,
  themeLabel,
  writeTheme,
} from "./theme";

function memoryStorage(initial: Record<string, string> = {}) {
  const data = new Map(Object.entries(initial));
  return {
    data,
    getItem: (key: string) => data.get(key) ?? null,
    setItem: (key: string, value: string) => void data.set(key, value),
    removeItem: (key: string) => void data.delete(key),
  };
}

const throwing = {
  getItem: () => {
    throw new Error("blocked");
  },
  setItem: () => {
    throw new Error("blocked");
  },
  removeItem: () => {
    throw new Error("blocked");
  },
};

describe("theme preference", () => {
  it("accepts only known values and defaults to the system theme", () => {
    expect(parseTheme("dark")).toBe("dark");
    expect(parseTheme("light")).toBe("light");
    expect(parseTheme("system")).toBe("system");
    expect(parseTheme("<script>")).toBe("system");
    expect(parseTheme(null)).toBe("system");
    expect(parseTheme(42)).toBe("system");
  });

  it("cycles auto, light, dark", () => {
    expect(nextTheme("system")).toBe("light");
    expect(nextTheme("light")).toBe("dark");
    expect(nextTheme("dark")).toBe("system");
    expect(themeLabel("system")).toBe("Auto");
  });

  it("resolves explicit choices over the system preference", () => {
    expect(resolveTheme("system", true)).toBe("dark");
    expect(resolveTheme("system", false)).toBe("light");
    expect(resolveTheme("light", true)).toBe("light");
    expect(resolveTheme("dark", false)).toBe("dark");
  });

  it("stores explicit choices and removes the key for the default", () => {
    const storage = memoryStorage();
    expect(writeTheme("dark", storage)).toBe(true);
    expect(storage.data.get(THEME_KEY)).toBe("dark");
    expect(readTheme(storage)).toBe("dark");
    expect(writeTheme("system", storage)).toBe(true);
    expect(storage.data.size).toBe(0);
  });

  it("ignores corrupted stored values", () => {
    expect(readTheme(memoryStorage({ [THEME_KEY]: "neon" }))).toBe("system");
  });

  it("never throws when storage is blocked or missing", () => {
    expect(readTheme(throwing)).toBe("system");
    expect(writeTheme("dark", throwing)).toBe(false);
    expect(writeTheme("dark", undefined)).toBe(false);
  });
});
