import {
  useRef,
  useState,
  type ChangeEvent,
  type DragEvent,
  type FormEvent,
} from "react";
import {
  BookMarked,
  Database,
  ExternalLink,
  FileUp,
  History,
  Loader2,
  Plus,
  RefreshCw,
  SquarePen,
  Trash2,
  X,
} from "lucide-react";
import { ingestArxivIds, ingestPdfFiles } from "../api/client";
import type {
  HealthResponse,
  IngestResponse,
  KnownPaperRecord,
  ResearchSession,
} from "../types/api";
import { paperExternalUrl } from "../utils/citations";

interface LeftSidebarProps {
  health: HealthResponse | null;
  healthError: string | null;
  onRefreshHealth: () => Promise<void>;
  onIngested: (response: IngestResponse) => void;
  sessions: ResearchSession[];
  activeSessionId: string | null;
  onSelectSession: (session: ResearchSession) => void;
  onDeleteSession: (sessionId: string) => void;
  onNewResearch: () => void;
  knownPapers: KnownPaperRecord[];
  onCloseMobile?: () => void;
}

export function LeftSidebar({
  health,
  healthError,
  onRefreshHealth,
  onIngested,
  sessions,
  activeSessionId,
  onSelectSession,
  onDeleteSession,
  onNewResearch,
  knownPapers,
  onCloseMobile,
}: LeftSidebarProps) {
  const [arxivInput, setArxivInput] = useState("");
  const [isIngesting, setIsIngesting] = useState(false);
  const [isDragOver, setIsDragOver] = useState(false);
  const [statusMessage, setStatusMessage] = useState<string | null>(null);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const handleArxivSubmit = async (e: FormEvent) => {
    e.preventDefault();
    const ids = arxivInput
      .split(/[\s,]+/)
      .map((s) => s.trim())
      .filter(Boolean);
    if (ids.length === 0) {
      setErrorMessage("Enter one or more arXiv IDs (e.g. 1706.03762, 1810.04805).");
      return;
    }

    setIsIngesting(true);
    setErrorMessage(null);
    setStatusMessage(`Fetching & indexing ${ids.length} arXiv paper(s)...`);

    try {
      const result = await ingestArxivIds(ids);
      setArxivInput("");
      setStatusMessage(
        `Indexed ${result.total_chunks_indexed} chunk(s) across ${result.papers.length} paper(s).`,
      );
      onIngested(result);
    } catch (err) {
      setStatusMessage(null);
      setErrorMessage(err instanceof Error ? err.message : String(err));
    } finally {
      setIsIngesting(false);
    }
  };

  const uploadPdfList = async (files: File[]) => {
    const pdfs = files.filter(
      (f) => f.type === "application/pdf" || f.name.toLowerCase().endsWith(".pdf"),
    );
    if (pdfs.length === 0) {
      setErrorMessage("Only PDF files (.pdf) are supported for upload.");
      return;
    }

    setIsIngesting(true);
    setErrorMessage(null);
    setStatusMessage(`Parsing & indexing ${pdfs.length} PDF(s)...`);

    try {
      const result = await ingestPdfFiles(pdfs);
      setStatusMessage(
        `Indexed ${result.total_chunks_indexed} chunk(s) from ${result.papers.length} PDF(s).`,
      );
      onIngested(result);
    } catch (err) {
      setStatusMessage(null);
      setErrorMessage(err instanceof Error ? err.message : String(err));
    } finally {
      setIsIngesting(false);
      if (fileInputRef.current) {
        fileInputRef.current.value = "";
      }
    }
  };

  const handleFileSelect = (e: ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files.length > 0) {
      void uploadPdfList(Array.from(e.target.files));
    }
  };

  const handleDrop = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDragOver(false);
    if (isIngesting) return;
    if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      void uploadPdfList(Array.from(e.dataTransfer.files));
    }
  };

  return (
    <div className="flex h-full flex-col bg-[var(--rp-surface)] text-[var(--rp-text)]">
      {/* Top Action */}
      <div className="flex items-center justify-between gap-2 border-b border-[var(--rp-border)] p-3.5">
        <button
          type="button"
          onClick={() => {
            onNewResearch();
            onCloseMobile?.();
          }}
          className="flex flex-1 items-center justify-center gap-2 rounded-lg bg-[#6366F1] px-3 py-2 text-xs font-semibold text-white transition-colors hover:bg-[#4F46E5]"
        >
          <SquarePen className="h-3.5 w-3.5" />
          New Research
        </button>

        {onCloseMobile && (
          <button
            type="button"
            onClick={onCloseMobile}
            aria-label="Close navigation sidebar"
            className="rounded-md p-1.5 text-[var(--rp-text-secondary)] hover:bg-[var(--rp-surface-subtle)] hover:text-[var(--rp-text)] lg:hidden"
          >
            <X className="h-4 w-4" />
          </button>
        )}
      </div>

      {/* Scrollable Sections */}
      <div className="flex-1 space-y-5 overflow-y-auto p-3.5">
        {/* Backend Status */}
        <section aria-label="Backend status" className="rounded-lg border border-[var(--rp-border)] bg-[var(--rp-bg)] p-3">
          <div className="flex items-center justify-between gap-2">
            <span className="inline-flex items-center gap-1.5 text-xs font-semibold">
              <span
                className={`h-2 w-2 rounded-full ${
                  health ? "bg-[#14B8A6]" : "bg-red-500"
                }`}
              />
              {health ? "Backend Connected" : "Backend Unreachable"}
            </span>
            <button
              type="button"
              onClick={() => void onRefreshHealth()}
              aria-label="Refresh backend status"
              title="Refresh backend status"
              className="rounded p-1 text-[var(--rp-text-secondary)] hover:bg-[var(--rp-surface)] hover:text-[var(--rp-text)]"
            >
              <RefreshCw className="h-3.5 w-3.5" />
            </button>
          </div>

          {health ? (
            <div className="mt-2 space-y-1 font-mono text-[11px] text-[var(--rp-text-secondary)]">
              <div className="flex items-center justify-between">
                <span>Indexed chunks</span>
                <span className="font-semibold text-[var(--rp-text)]">
                  {health.indexed_chunks.toLocaleString()}
                </span>
              </div>
              <div className="flex items-center justify-between">
                <span>Collection</span>
                <span className="truncate pl-2">{health.collection}</span>
              </div>
              <div className="flex items-center justify-between">
                <span>Gemini API</span>
                <span
                  className={
                    health.gemini_configured ? "text-[#14B8A6]" : "text-amber-600 dark:text-amber-400"
                  }
                >
                  {health.gemini_configured ? "Ready" : "Missing key"}
                </span>
              </div>
              <div className="flex items-center justify-between">
                <span>Neo4j GraphRAG</span>
                <span className={health.graph_configured ? "text-[#14B8A6]" : ""}>
                  {health.graph_configured ? "Enabled" : "Off"}
                </span>
              </div>
            </div>
          ) : (
            <p className="mt-1.5 text-[11px] text-red-600 dark:text-red-400">
              {healthError ?? "Could not reach /api/health."}
            </p>
          )}
        </section>

        {/* Paper Ingestion */}
        <section aria-label="Paper ingestion">
          <div className="mb-2 flex items-center gap-1.5 font-display text-xs font-semibold uppercase tracking-wider text-[var(--rp-text-secondary)]">
            <Database className="h-3.5 w-3.5 text-[#6366F1]" />
            Ingest Papers
          </div>

          <form onSubmit={handleArxivSubmit} className="space-y-2">
            <label htmlFor="sidebar-arxiv-input" className="sr-only">
              Comma-separated arXiv IDs
            </label>
            <div className="flex gap-1.5">
              <input
                id="sidebar-arxiv-input"
                type="text"
                value={arxivInput}
                onChange={(e) => setArxivInput(e.target.value)}
                disabled={isIngesting}
                placeholder="1706.03762, 1810.04805"
                className="min-w-0 flex-1 rounded-lg border border-[var(--rp-border)] bg-[var(--rp-bg)] px-2.5 py-1.5 font-mono text-xs text-[var(--rp-text)] placeholder:text-[var(--rp-text-secondary)] focus:border-[#6366F1] focus:outline-none disabled:opacity-60"
              />
              <button
                type="submit"
                disabled={isIngesting}
                aria-label="Ingest arXiv IDs"
                className="inline-flex items-center gap-1 rounded-lg border border-[var(--rp-border)] bg-[var(--rp-bg)] px-2.5 py-1.5 text-xs font-medium hover:border-[#6366F1] disabled:opacity-60"
              >
                {isIngesting ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                ) : (
                  <Plus className="h-3.5 w-3.5" />
                )}
                Add
              </button>
            </div>
          </form>

          {/* Drag-and-drop PDF dropzone */}
          <div
            onDragOver={(e) => {
              e.preventDefault();
              if (!isIngesting) setIsDragOver(true);
            }}
            onDragLeave={() => setIsDragOver(false)}
            onDrop={handleDrop}
            className={`mt-2 rounded-lg border border-dashed p-3 text-center transition-colors ${
              isDragOver
                ? "border-[#6366F1] bg-[#6366F1]/10"
                : "border-[var(--rp-border)] bg-[var(--rp-bg)]"
            }`}
          >
            <input
              ref={fileInputRef}
              type="file"
              accept=".pdf,application/pdf"
              multiple
              onChange={handleFileSelect}
              className="hidden"
            />
            <button
              type="button"
              disabled={isIngesting}
              onClick={() => fileInputRef.current?.click()}
              className="inline-flex w-full flex-col items-center gap-1 text-xs text-[var(--rp-text-secondary)] hover:text-[var(--rp-text)] disabled:opacity-50"
            >
              <FileUp className="h-4 w-4 text-[#6366F1]" />
              <span className="font-medium text-[var(--rp-text)]">
                Drop PDFs here or click to upload
              </span>
              <span className="text-[10px]">Parsed via Docling &amp; OCR fallback</span>
            </button>
          </div>

          {statusMessage && (
            <p className="mt-2 rounded-md border border-[#14B8A6]/35 bg-[#14B8A6]/10 px-2.5 py-1.5 text-[11px] text-[#0F766E] dark:text-[#14B8A6]">
              {statusMessage}
            </p>
          )}
          {errorMessage && (
            <p
              role="alert"
              className="mt-2 rounded-md border border-red-500/35 bg-red-500/10 px-2.5 py-1.5 text-[11px] text-red-700 dark:text-red-300"
            >
              {errorMessage}
            </p>
          )}
        </section>

        {/* Research Session History (localStorage) */}
        <section aria-label="Research session history">
          <div className="mb-2 flex items-center justify-between font-display text-xs font-semibold uppercase tracking-wider text-[var(--rp-text-secondary)]">
            <span className="inline-flex items-center gap-1.5">
              <History className="h-3.5 w-3.5 text-[#6366F1]" />
              Session History
            </span>
            <span className="font-mono text-[10px] font-normal">local</span>
          </div>

          {sessions.length === 0 ? (
            <p className="rounded-lg border border-dashed border-[var(--rp-border)] bg-[var(--rp-bg)] p-3 text-[11px] text-[var(--rp-text-secondary)]">
              Completed queries are saved in this browser for instant replay.
            </p>
          ) : (
            <ul className="space-y-1.5">
              {sessions.map((session) => {
                const isActive = session.id === activeSessionId;
                return (
                  <li key={session.id} className="group flex items-center gap-1">
                    <button
                      type="button"
                      onClick={() => {
                        onSelectSession(session);
                        onCloseMobile?.();
                      }}
                      className={`min-w-0 flex-1 rounded-lg border px-2.5 py-2 text-left text-xs transition-colors ${
                        isActive
                          ? "border-[#6366F1] bg-[#6366F1]/10 text-[var(--rp-text)]"
                          : "border-[var(--rp-border)] bg-[var(--rp-bg)] text-[var(--rp-text-secondary)] hover:text-[var(--rp-text)]"
                      }`}
                    >
                      <div className="truncate font-medium text-[var(--rp-text)]">
                        {session.query}
                      </div>
                      <div className="mt-0.5 flex items-center gap-2 font-mono text-[10px]">
                        <span>{session.retrievalSelection}</span>
                        {session.report && (
                          <span>
                            &middot; {session.report.verification_summary.supported}/
                            {session.report.verification_summary.total_claims} supported
                          </span>
                        )}
                      </div>
                    </button>
                    <button
                      type="button"
                      onClick={() => onDeleteSession(session.id)}
                      aria-label={`Delete session ${session.query}`}
                      className="rounded p-1.5 text-[var(--rp-text-secondary)] opacity-60 hover:bg-[var(--rp-surface-subtle)] hover:text-red-500 group-hover:opacity-100"
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                    </button>
                  </li>
                );
              })}
            </ul>
          )}
        </section>

        {/* Known Papers (Ingested & Cited in Sessions) */}
        <section aria-label="Paper library">
          <div className="mb-2 flex items-center justify-between font-display text-xs font-semibold uppercase tracking-wider text-[var(--rp-text-secondary)]">
            <span className="inline-flex items-center gap-1.5">
              <BookMarked className="h-3.5 w-3.5 text-[#14B8A6]" />
              Discovered Papers
            </span>
            <span className="font-mono text-[10px] font-normal">{knownPapers.length}</span>
          </div>

          {knownPapers.length === 0 ? (
            <p className="rounded-lg border border-dashed border-[var(--rp-border)] bg-[var(--rp-bg)] p-3 text-[11px] text-[var(--rp-text-secondary)]">
              Ingested papers and cited sources appear here. (The backend exposes total chunk
              count via <code className="text-[10px]">/api/health</code> without a global paper
              catalog endpoint.)
            </p>
          ) : (
            <ul className="space-y-1.5">
              {knownPapers.slice(0, 20).map((paper) => {
                const extUrl = paperExternalUrl(paper.paper_id, paper.arxiv_url);
                return (
                  <li
                    key={paper.paper_id}
                    className="rounded-lg border border-[var(--rp-border)] bg-[var(--rp-bg)] px-2.5 py-2 text-[11px]"
                  >
                    <div className="flex items-start justify-between gap-1.5">
                      <span className="line-clamp-2 font-medium text-[var(--rp-text)]">
                        {paper.title}
                      </span>
                      {extUrl && (
                        <a
                          href={extUrl}
                          target="_blank"
                          rel="noreferrer"
                          aria-label={`Open ${paper.title}`}
                          className="shrink-0 text-[#6366F1] hover:opacity-80"
                        >
                          <ExternalLink className="h-3 w-3" />
                        </a>
                      )}
                    </div>
                    <div className="mt-1 flex flex-wrap items-center gap-1.5 font-mono text-[10px] text-[var(--rp-text-secondary)]">
                      <span>{paper.paper_id}</span>
                      {typeof paper.chunks_indexed === "number" && (
                        <span>&middot; {paper.chunks_indexed} chunks</span>
                      )}
                      {typeof paper.total_pages === "number" && (
                        <span>&middot; {paper.total_pages}p</span>
                      )}
                      <span className="rounded bg-[var(--rp-surface)] px-1 py-0.2">
                        {paper.source}
                      </span>
                    </div>
                  </li>
                );
              })}
            </ul>
          )}
        </section>
      </div>
    </div>
  );
}

