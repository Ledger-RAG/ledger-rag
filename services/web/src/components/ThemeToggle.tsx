import { useEffect, useState } from "react";
import { Monitor, Moon, Sun } from "lucide-react";
import {
  applyTheme,
  nextTheme,
  readTheme,
  themeLabel,
  writeTheme,
  type ThemePreference,
} from "../theme";

const ICONS = { system: Monitor, light: Sun, dark: Moon } as const;

/**
 * Cycles Auto, Light and Dark. Only an explicit choice is stored, and storage
 * failures never affect the interface.
 */
export function ThemeToggle() {
  const [preference, setPreference] = useState<ThemePreference>(() =>
    readTheme(),
  );
  useEffect(() => {
    applyTheme(preference);
    if (preference !== "system") return;
    const query = window.matchMedia("(prefers-color-scheme: dark)");
    const sync = () => applyTheme("system");
    query.addEventListener("change", sync);
    return () => query.removeEventListener("change", sync);
  }, [preference]);
  const Icon = ICONS[preference];
  const next = nextTheme(preference);
  return (
    <button
      type="button"
      className="theme-toggle"
      data-theme-preference={preference}
      aria-label={`Colour theme: ${themeLabel(preference)}. Switch to ${themeLabel(next)}.`}
      title={`Theme: ${themeLabel(preference)}`}
      onClick={() => {
        writeTheme(next);
        setPreference(next);
      }}
    >
      <Icon size={15} />
      <span>{themeLabel(preference)}</span>
    </button>
  );
}
