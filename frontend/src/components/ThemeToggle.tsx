import { Moon, Sun } from "lucide-react";
import type { ThemeMode } from "../utils/storage";

interface ThemeToggleProps {
  theme: ThemeMode;
  onToggle: () => void;
}

export function ThemeToggle({ theme, onToggle }: ThemeToggleProps) {
  const isDark = theme === "dark";
  return (
    <button
      type="button"
      onClick={onToggle}
      aria-label={isDark ? "Switch to light theme" : "Switch to dark theme"}
      title={isDark ? "Switch to light theme" : "Switch to dark theme"}
      className="inline-flex items-center gap-1.5 rounded-lg border border-[var(--rp-border)] bg-[var(--rp-surface)] px-2.5 py-1.5 text-xs font-medium text-[var(--rp-text-secondary)] transition-colors hover:text-[var(--rp-text)]"
    >
      {isDark ? <Sun className="h-3.5 w-3.5 text-[#14B8A6]" /> : <Moon className="h-3.5 w-3.5" />}
      <span className="hidden sm:inline">{isDark ? "Light" : "Dark"}</span>
    </button>
  );
}

