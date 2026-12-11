import { useMemo, useState, type FormEvent } from "react";
import { flushSync } from "react-dom";
import {
  Check,
  Copy,
  Download,
  FileCheck2,
  Play,
  Printer,
  Square,
} from "lucide-react";
import ReactMarkdown from "react-markdown";
import rehypeKatex from "rehype-katex";
import remarkGfm from "remark-gfm";
import remarkMath from "remark-math";
import type {
  CitationEntry,
  FinalResearchReport,
  NodeName,
  NodeTransitionEvent,
  RetrievalSelection,
} from "../types/api";
import {
  CITE_HREF_PREFIX,
  formatReportAsMarkdown,
  linkifyInlineCitations,
  stripTrailingAuditSection,
} from "../utils/citations";
import { EXAMPLE_QUERIES } from "./LandingPage";
import { WorkflowVisualizer } from "./WorkflowVisualizer";

interface CenterResearchPanelProps {
  query: string;
  onQueryChange: (value: string) => void;
  retrievalSelection: RetrievalSelection;
  onRetrievalSelectionChange: (mode: RetrievalSelection) => void;
  graphConfigured: boolean;
  isStreaming: boolean;
  onSubmitQuery: () => void;
  onCancelStream: () => void;
  activeNode: NodeName | null;
  failedNode: NodeName | null;
  completedNodes: Set<NodeName>;
  iterationCount: number;
  maxIterations: number;
  elapsedMs: number | null;
  lastEvents: Partial<Record<NodeName, NodeTransitionEvent>>;
  nodeHistory: NodeTransitionEvent[];
  streamError: string | null;
  report: FinalResearchReport | null;
  onSelectCitation: (chunkId: string) => void;
  onBeforePrint?: () => void;
}

export function CenterResearchPanel({
  query,
  onQueryChange,
  retrievalSelection,
  onRetrievalSelectionChange,
  graphConfigured,
  isStreaming,
  onSubmitQuery,
  onCancelStream,
  activeNode,
  failedNode,
  completedNodes,
  iterationCount,
  maxIterations,
  elapsedMs,
  lastEvents,
  nodeHistory,
  streamError,
  report,
  onSelectCitation,
  onBeforePrint,
}: CenterResearchPanelProps) {
  const [copied, setCopied] = useState(false);

  const citationMap = useMemo(() => {
    const map = new Map<string, CitationEntry>();
    if (report) {
      for (const c of report.citations) {
        map.set(c.chunk_id, c);
      }
    }
    return map;
  }, [report]);

  const handleSubmit = (e: FormEvent) => {
    e.preventDefault();
    if (!query.trim() || isStreaming) {
      return;
    }
    onSubmitQuery();
  };

  const displayMarkdown = useMemo(() => {
    if (!report) return "";
    const cleanBody = stripTrailingAuditSection(
      report.report_markdown,
      report.claims.length > 0,
    );
    return linkifyInlineCitations(cleanBody, citationMap);
  }, [report, citationMap]);

  const exportMarkdownText = useMemo(() => {
    if (!report) return "";
    const rawBody = stripTrailingAuditSection(
      report.report_markdown,
      report.claims.length > 0,
    );
    return formatReportAsMarkdown(report, rawBody);
  }, [report]);

  const handleCopyReport = async () => {
    if (!exportMarkdownText) return;
    try {
      await navigator.clipboard.writeText(exportMarkdownText);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
    } catch {
      // Ignore clipboard permission failures gracefully.
    }
  };

  const handleDownloadMarkdown = () => {
    if (!exportMarkdownText) return;
    const blob = new Blob([exportMarkdownText], { type: "text/markdown" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = "researchpilot-report.md";
    link.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
  };

  const handlePrintPdf = () => {
    flushSync(() => {
      onBeforePrint?.();
    });
    window.print();
  };

  return (
    <div className="mx-auto flex w-full max-w-4xl flex-col gap-5">
      {/* Query Composer */}
      <section
        aria-label="Research query composer"
        className="research-controls rounded-xl border border-[var(--rp-border)] bg-[var(--rp-surface)] p-4"
      >
        <form onSubmit={handleSubmit} className="space-y-3">
          <label
            htmlFor="workspace-query-input"
            className="block font-display text-xs font-semibold uppercase tracking-wider text-[var(--rp-text-secondary)]"
          >
            Research Question
          </label>
          <div className="flex flex-col gap-2 sm:flex-row">
            <input
              id="workspace-query-input"
              type="text"
              value={query}
              onChange={(e) => onQueryChange(e.target.value)}
              disabled={isStreaming}
              placeholder="Ask a scientific cross-paper question..."
              className="min-w-0 flex-1 rounded-lg border border-[var(--rp-border)] bg-[var(--rp-bg)] px-3.5 py-2.5 text-sm text-[var(--rp-text)] placeholder:text-[var(--rp-text-secondary)] focus:border-[#6366F1] focus:outline-none disabled:opacity-60"
            />

            <select
              value={retrievalSelection}
              onChange={(e) => onRetrievalSelectionChange(e.target.value as RetrievalSelection)}
              disabled={isStreaming}
              aria-label="Retrieval mode"
              className="rounded-lg border border-[var(--rp-border)] bg-[var(--rp-bg)] px-3 py-2.5 text-xs font-medium text-[var(--rp-text)] focus:border-[#6366F1] focus:outline-none disabled:opacity-60"
            >
              <option value="hybrid_rerank">Hybrid + Rerank (E3/E4)</option>
              <option value="graph_rag" disabled={!graphConfigured}>
                {graphConfigured ? "GraphRAG (E5 · Neo4j)" : "GraphRAG (Neo4j unconfigured)"}
              </option>
              <option value="hybrid">Hybrid RRF (E2)</option>
              <option value="vector_only">Vector Only (E1)</option>
            </select>

            {isStreaming ? (
              <button
                type="button"
                onClick={onCancelStream}
                className="inline-flex items-center justify-center gap-1.5 rounded-lg bg-red-600 px-4 py-2.5 text-xs font-semibold text-white transition-colors hover:bg-red-700"
              >
                <Square className="h-3.5 w-3.5" />
                Cancel
              </button>
            ) : (
              <button
                type="submit"
                disabled={!query.trim()}
                className="inline-flex items-center justify-center gap-1.5 rounded-lg bg-[#6366F1] px-4 py-2.5 text-xs font-semibold text-white transition-colors hover:bg-[#4F46E5] disabled:cursor-not-allowed disabled:opacity-50"
              >
                <Play className="h-3.5 w-3.5" />
                Run Research
              </button>
            )}
          </div>

          <div className="flex flex-wrap items-center gap-1.5">
            <span className="font-mono text-[10px] uppercase tracking-wider text-[var(--rp-text-secondary)]">
              Prompts:
            </span>
            {EXAMPLE_QUERIES.map((sample) => (
              <button
                key={sample}
                type="button"
                disabled={isStreaming}
                onClick={() => onQueryChange(sample)}
                className="rounded-md border border-[var(--rp-border)] bg-[var(--rp-bg)] px-2 py-0.5 text-left text-[11px] text-[var(--rp-text-secondary)] transition-colors hover:border-[#6366F1]/50 hover:text-[var(--rp-text)] disabled:opacity-50"
              >
                {sample}
              </button>
            ))}
          </div>
        </form>
      </section>

      {/* Multi-Agent SSE Visualizer */}
      <WorkflowVisualizer
        isStreaming={isStreaming}
        activeNode={activeNode}
        failedNode={failedNode}
        completedNodes={completedNodes}
        hasReport={report !== null}
        iterationCount={iterationCount}
        maxIterations={maxIterations}
        elapsedMs={elapsedMs}
        lastEvents={lastEvents}
        nodeHistory={nodeHistory}
        streamError={streamError}
      />

      {/* Research Report Reader */}
      {isStreaming && !report ? (
        <section
          aria-busy="true"
          aria-label="Generating verified research report"
          className="rounded-xl border border-[var(--rp-border)] bg-[var(--rp-surface)] p-6"
        >
          <div className="space-y-3 animate-pulse">
            <div className="h-5 w-1/3 rounded bg-[var(--rp-surface-subtle)]" />
            <div className="h-3.5 w-full rounded bg-[var(--rp-surface-subtle)]" />
            <div className="h-3.5 w-5/6 rounded bg-[var(--rp-surface-subtle)]" />
            <div className="h-24 w-full rounded bg-[var(--rp-surface-subtle)]" />
            <div className="h-3.5 w-4/5 rounded bg-[var(--rp-surface-subtle)]" />
          </div>
        </section>
      ) : !report ? (
        <section className="rounded-xl border border-dashed border-[var(--rp-border)] bg-[var(--rp-surface)] p-10 text-center">
          <FileCheck2 className="mx-auto h-7 w-7 text-[var(--rp-text-secondary)]" />
          <h3 className="mt-3 font-display text-base font-semibold text-[var(--rp-text)]">
            Ready to synthesize evidence-grounded reports
          </h3>
          <p className="mx-auto mt-1.5 max-w-md text-xs leading-relaxed text-[var(--rp-text-secondary)]">
            Submit a question above to retrieve indexed passages, draft a cited Markdown report with
            tables and KaTeX equations, and inspect claim-by-claim verification audits.
          </p>
        </section>
      ) : (
        <article className="research-report rounded-xl border border-[var(--rp-border)] bg-[var(--rp-surface)]">
          {/* Report Action Toolbar */}
          <div className="report-controls flex flex-wrap items-center justify-between gap-3 border-b border-[var(--rp-border)] px-5 py-3">
            <div>
              <h2 className="font-display text-sm font-semibold text-[var(--rp-text)]">
                Verified Research Report
              </h2>
              <p className="font-mono text-[11px] text-[var(--rp-text-secondary)]">
                {report.verification_summary.total_claims} claims &middot;{" "}
                {report.citations.length} cited sources &middot; Click any inline citation to
                inspect
              </p>
            </div>

            <div className="flex flex-wrap items-center gap-2 text-xs">
              <button
                type="button"
                onClick={() => void handleCopyReport()}
                className="inline-flex items-center gap-1.5 rounded-lg border border-[var(--rp-border)] bg-[var(--rp-bg)] px-2.5 py-1.5 font-medium text-[var(--rp-text)] hover:border-[#6366F1]/50"
              >
                {copied ? (
                  <>
                    <Check className="h-3.5 w-3.5 text-[#14B8A6]" />
                    Copied
                  </>
                ) : (
                  <>
                    <Copy className="h-3.5 w-3.5" />
                    Copy
                  </>
                )}
              </button>

              <button
                type="button"
                onClick={handleDownloadMarkdown}
                className="inline-flex items-center gap-1.5 rounded-lg border border-[var(--rp-border)] bg-[var(--rp-bg)] px-2.5 py-1.5 font-medium text-[var(--rp-text)] hover:border-[#6366F1]/50"
              >
                <Download className="h-3.5 w-3.5" />
                Markdown
              </button>

              <button
                type="button"
                onClick={handlePrintPdf}
                className="inline-flex items-center gap-1.5 rounded-lg border border-[var(--rp-border)] bg-[var(--rp-bg)] px-2.5 py-1.5 font-medium text-[var(--rp-text)] hover:border-[#6366F1]/50"
              >
                <Printer className="h-3.5 w-3.5" />
                Print / PDF
              </button>
            </div>
          </div>

          {/* Main Report Prose */}
          <div className="px-6 py-6 sm:px-8">
            <div className="mb-4 border-b border-[var(--rp-border)] pb-3 font-display text-sm font-medium text-[var(--rp-text-secondary)]">
              Query: <span className="text-[var(--rp-text)]">{report.query}</span>
            </div>

            <div className="markdown-body">
              <ReactMarkdown
                remarkPlugins={[remarkGfm, remarkMath]}
                rehypePlugins={[rehypeKatex]}
                components={{
                  a: ({ href, children }) => {
                    if (href && href.startsWith(CITE_HREF_PREFIX)) {
                      const chunkId = decodeURIComponent(href.slice(CITE_HREF_PREFIX.length));
                      const cit = citationMap.get(chunkId);
                      return (
                        <button
                          type="button"
                          onClick={() => onSelectCitation(chunkId)}
                          title={cit ? `${cit.title} · p.${cit.page_number} [${chunkId}]` : chunkId}
                          className="mx-0.5 inline-flex items-center rounded border border-[#6366F1]/35 bg-[#6366F1]/10 px-1.5 py-0.2 align-baseline font-mono text-[11px] font-medium text-[#4F46E5] transition-colors hover:bg-[#6366F1]/20 dark:text-[#A5B4FC]"
                        >
                          {children}
                        </button>
                      );
                    }
                    return (
                      <a
                        href={href}
                        target="_blank"
                        rel="noreferrer"
                        className="text-[#6366F1] underline decoration-[#6366F1]/40 underline-offset-2 hover:decoration-[#6366F1]"
                      >
                        {children}
                      </a>
                    );
                  },
                }}
              >
                {displayMarkdown}
              </ReactMarkdown>
            </div>

            {/* Print-only Claim Audit & Sources Appendix */}
            <div className="mt-8 hidden border-t border-[var(--rp-border)] pt-5 print:block">
              <h2 className="font-display text-base font-semibold">Claim Verification Audit</h2>
              <p className="mt-1 text-xs text-[var(--rp-text-secondary)]">
                Summary: Supported {report.verification_summary.supported} &middot; Partially
                Supported {report.verification_summary.partially_supported} &middot; Unsupported{" "}
                {report.verification_summary.unsupported} &middot; Contradicted{" "}
                {report.verification_summary.contradicted}
              </p>
              <div className="mt-3 space-y-2.5 text-xs">
                {report.claims.map((claim) => (
                  <div key={claim.claim_id}>
                    <strong>
                      {claim.claim_id} ({claim.status}):
                    </strong>{" "}
                    {claim.statement}
                    {claim.evidence_chunk_ids.length > 0 && (
                      <div className="font-mono text-[10px]">
                        Evidence: {claim.evidence_chunk_ids.join(", ")}
                      </div>
                    )}
                  </div>
                ))}
              </div>
              <h2 className="mt-5 font-display text-base font-semibold">Sources</h2>
              <ul className="mt-2 list-disc space-y-1 pl-4 text-xs">
                {report.citations.map((cit) => (
                  <li key={cit.chunk_id}>
                    <code>{cit.chunk_id}</code> &middot; {cit.title} &middot; p.{cit.page_number}
                  </li>
                ))}
              </ul>
            </div>
          </div>
        </article>
      )}
    </div>
  );
}

