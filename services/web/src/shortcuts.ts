export type KeyLike = {
  key: string;
  shiftKey: boolean;
  metaKey: boolean;
  ctrlKey: boolean;
  isComposing?: boolean;
};

/**
 * Enter and Cmd/Ctrl+Enter submit; Shift+Enter inserts a newline. Composition
 * (IME) keystrokes never submit.
 */
export function shouldSubmit(event: KeyLike): boolean {
  if (event.key !== "Enter" || event.isComposing) return false;
  return event.metaKey || event.ctrlKey || !event.shiftKey;
}

export function isMac(
  platform: string = globalThis.navigator?.platform ?? "",
): boolean {
  return /mac|iphone|ipad|ipod/i.test(platform);
}

export function modifierLabel(platform?: string): string {
  return isMac(platform) ? "⌘" : "Ctrl";
}

export const SHORTCUTS: { keys: string[]; action: string }[] = [
  { keys: ["Mod", "Enter"], action: "Send the question" },
  { keys: ["Shift", "Enter"], action: "New line in the question" },
  { keys: ["Mod", "K"], action: "Search this session" },
  { keys: ["Esc"], action: "Close the inspector, dialog or details" },
];
