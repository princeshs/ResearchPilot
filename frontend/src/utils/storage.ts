import type {
  FinalResearchReport,
  IngestPaperSummary,
  KnownPaperRecord,
  ResearchSession,
} from "../types/api";

const SESSIONS_KEY = "researchpilot_sessions_v1";
const PAPERS_KEY = "researchpilot_papers_v1";
const THEME_KEY = "researchpilot_theme";
const MAX_SESSIONS = 25;
const MAX_PAPERS = 100;

export type ThemeMode = "light" | "dark";

export function loadStoredTheme(): ThemeMode {
  try {
    const saved = localStorage.getItem(THEME_KEY);
    if (saved === "dark" || saved === "light") {
      return saved;
    }
    if (window.matchMedia?.("(prefers-color-scheme: dark)").matches) {
      return "dark";
    }
  } catch {
    // Ignore storage access failures.
  }
  return "light";
}

export function saveStoredTheme(theme: ThemeMode): void {
  try {
    localStorage.setItem(THEME_KEY, theme);
  } catch {
    // Ignore storage access failures.
  }
}

export function loadSessions(): ResearchSession[] {
  try {
    const raw = localStorage.getItem(SESSIONS_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? (parsed as ResearchSession[]) : [];
  } catch {
    return [];
  }
}

export function saveSessions(sessions: ResearchSession[]): void {
  try {
    localStorage.setItem(SESSIONS_KEY, JSON.stringify(sessions.slice(0, MAX_SESSIONS)));
  } catch {
    // Ignore quota failures cleanly.
  }
}

export function loadKnownPapers(): KnownPaperRecord[] {
  try {
    const raw = localStorage.getItem(PAPERS_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? (parsed as KnownPaperRecord[]) : [];
  } catch {
    return [];
  }
}

export function saveKnownPapers(papers: KnownPaperRecord[]): void {
  try {
    localStorage.setItem(PAPERS_KEY, JSON.stringify(papers.slice(0, MAX_PAPERS)));
  } catch {
    // Ignore quota failures cleanly.
  }
}

export function mergeIngestedPapers(
  existing: KnownPaperRecord[],
  ingested: IngestPaperSummary[],
): KnownPaperRecord[] {
  const byId = new Map<string, KnownPaperRecord>();
  for (const item of existing) {
    byId.set(item.paper_id, item);
  }
  const now = new Date().toISOString();
  for (const paper of ingested) {
    const isArxiv = /^\d{4}\.\d{4,5}(?:v\d+)?$/.test(paper.paper_id);
    byId.set(paper.paper_id, {
      paper_id: paper.paper_id,
      title: paper.title,
      source: "ingested",
      arxiv_url: isArxiv ? `https://arxiv.org/abs/${paper.paper_id}` : undefined,
      total_pages: paper.total_pages,
      chunks_indexed: paper.chunks_indexed,
      used_ocr: paper.used_ocr,
      last_seen_at: now,
    });
  }
  return Array.from(byId.values()).sort((a, b) => b.last_seen_at.localeCompare(a.last_seen_at));
}

export function mergeCitedPapers(
  existing: KnownPaperRecord[],
  report: FinalResearchReport,
): KnownPaperRecord[] {
  const byId = new Map<string, KnownPaperRecord>();
  for (const item of existing) {
    byId.set(item.paper_id, item);
  }
  const now = new Date().toISOString();
  for (const cit of report.citations) {
    const prev = byId.get(cit.paper_id);
    if (prev && prev.source === "ingested") {
      byId.set(cit.paper_id, { ...prev, last_seen_at: now });
      continue;
    }
    byId.set(cit.paper_id, {
      paper_id: cit.paper_id,
      title: cit.title,
      source: "cited",
      arxiv_url: cit.arxiv_url,
      total_pages: prev?.total_pages,
      chunks_indexed: prev?.chunks_indexed,
      used_ocr: prev?.used_ocr,
      last_seen_at: now,
    });
  }
  return Array.from(byId.values()).sort((a, b) => b.last_seen_at.localeCompare(a.last_seen_at));
}

