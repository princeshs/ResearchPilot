import { useMemo, useState } from "react";
import { flushSync } from "react-dom";
import { ChevronDown, ChevronRight, Download, ExternalLink, FileCheck2, Printer } from "lucide-react";
import ReactMarkdown from "react-markdown";
import rehypeKatex from "rehype-katex";
import remarkGfm from "remark-gfm";
import remarkMath from "remark-math";
import type { CitationEntry, FinalResearchReport, VerificationStatus } from "../types/api";

interface VerifiedReportViewProps {
  report: FinalResearchReport | null;
  isStreaming: boolean;
}

const STATUS_BADGE_STYLES: Record<VerificationStatus, string> = {
  Supported: "bg-emerald-50 text-emerald-700 ring-1 ring-emerald-200",
  "Partially Supported": "bg-amber-50 text-amber-800 ring-1 ring-amber-200",
  Unsupported: "bg-rose-50 text-rose-700 ring-1 ring-rose-200",
  Contradicted: "bg-red-100 text-red-800 ring-1 ring-red-300",
};

function stripTrailingAuditSection(markdown: string, hasStructuredClaims: boolean): string {
  if (!hasStructuredClaims) {
    return markdown;
  }
  const marker = "\n---\n### Verification Audit Summary";
  const idx = markdown.indexOf(marker);
  return idx >= 0 ? markdown.slice(0, idx).trim() : markdown;
}

function citationUrl(citation: CitationEntry): string | undefined {
  if (/^https?:\/\/arxiv\.org\/abs\/[a-zA-Z0-9./-]+$/.test(citation.arxiv_url)) {
    return `${citation.arxiv_url.replace("/abs/", "/pdf/")}#page=${citation.page_number}`;
  }
  if (/^https?:\/\//.test(citation.arxiv_url)) return citation.arxiv_url;
  return undefined;
}

function downloadMarkdown(report: FinalResearchReport, article: string) {
  const lines = ["# ResearchPilot report", "", report.query, "", article, "", "## Claim audit", ""];
  for (const claim of report.claims) {
    lines.push(
      `### ${claim.claim_id} · ${claim.status}`, "", claim.statement, "", claim.rationale, "",
      `Evidence: ${claim.evidence_chunk_ids.join(", ") || "None cited"}`, "",
    );
  }
  lines.push("## Sources", "");
  for (const citation of report.citations) {
    const url = citationUrl(citation);
    lines.push(
      `- \`${citation.chunk_id}\` · ${citation.title} · p.${citation.page_number}${url ? ` · <${url}>` : ""}`,
    );
  }
  const url = URL.createObjectURL(new Blob([lines.join("\n") + "\n"], { type: "text/markdown" }));
  const link = document.createElement("a");
  link.href = url;
  link.download = "researchpilot-report.md";
  link.click();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export function VerifiedReportView({ report, isStreaming }: VerifiedReportViewProps) {
  const [auditExpanded, setAuditExpanded] = useState(true);
  const [sourcesExpanded, setSourcesExpanded] = useState(false);

  const citationMap = useMemo(() => {
    const map = new Map<string, CitationEntry>();
    if (report) {
      for (const c of report.citations) {
        map.set(c.chunk_id, c);
      }
    }
    return map;
  }, [report]);

  if (!report) {
    return (
      <section className="rounded-xl border border-dashed border-slate-300 bg-white p-8 text-center">
        <FileCheck2 className="mx-auto h-7 w-7 text-slate-400" />
        <h3 className="mt-2 text-sm font-medium text-slate-900">
          {isStreaming ? "Synthesizing and verifying research report..." : "No report generated yet"}
        </h3>
        <p className="mt-1 text-xs text-slate-500">
          Submit a research query above to view cited synthesis, rendered KaTeX equations, and
          claim-by-claim verification audits.
        </p>
      </section>
    );
  }

  const summary = report.verification_summary;
  const displayMarkdown = stripTrailingAuditSection(report.report_markdown, report.claims.length > 0);

  return (
    <section className="research-report space-y-4">
      {/* Verification Summary Bar */}
      <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-sm font-semibold text-slate-900">Verified Report &amp; Citation Audit</h2>
            <p className="text-xs text-slate-500">
              {summary.total_claims} claim(s) audited &bull; {report.iterations_executed} retry
              iteration(s) &bull; {report.citations.length} unique retrieved source(s)
            </p>
          </div>

          <div className="report-controls flex flex-wrap gap-2 text-xs">
            <button
              type="button"
              onClick={() => downloadMarkdown(report, displayMarkdown)}
              className="flex items-center gap-1 rounded border border-slate-300 px-2 py-1.5 hover:bg-slate-50"
            >
              <Download className="h-3.5 w-3.5" /> Markdown
            </button>
            <button
              type="button"
              onClick={() => {
                flushSync(() => {
                  setAuditExpanded(true);
                  setSourcesExpanded(true);
                });
                window.print();
              }}
              className="flex items-center gap-1 rounded border border-slate-300 px-2 py-1.5 hover:bg-slate-50"
            >
              <Printer className="h-3.5 w-3.5" /> Print / Save PDF
            </button>
          </div>
          <div className="flex flex-wrap items-center gap-2 text-xs font-medium">
            <span className="rounded-full bg-emerald-50 px-2.5 py-1 text-emerald-700 ring-1 ring-emerald-200">
              Supported: {summary.supported}
            </span>
            <span className="rounded-full bg-amber-50 px-2.5 py-1 text-amber-800 ring-1 ring-amber-200">
              Partially Supported: {summary.partially_supported}
            </span>
            <span className="rounded-full bg-rose-50 px-2.5 py-1 text-rose-700 ring-1 ring-rose-200">
              Unsupported: {summary.unsupported}
            </span>
            <span className="rounded-full bg-red-100 px-2.5 py-1 text-red-800 ring-1 ring-red-300">
              Contradicted: {summary.contradicted}
            </span>
          </div>
        </div>
      </div>

      {/* Rendered Markdown + GFM Tables + KaTeX Equations */}
      <article className="rounded-xl border border-slate-200 bg-white p-6 shadow-xs">
        <div className="markdown-body">
          <ReactMarkdown remarkPlugins={[remarkGfm, remarkMath]} rehypePlugins={[rehypeKatex]}>
            {displayMarkdown}
          </ReactMarkdown>
        </div>
      </article>

      {/* Expandable Claim Audit & Sources */}
      <div className="rounded-xl border border-slate-200 bg-white shadow-xs">
        <button
          type="button"
          onClick={() => setAuditExpanded((prev) => !prev)}
          className="flex w-full items-center justify-between px-4 py-3 text-left text-sm font-semibold text-slate-900 hover:bg-slate-50"
        >
          <span>Claim Audit &amp; Sources ({report.claims.length})</span>
          {auditExpanded ? (
            <ChevronDown className="h-4 w-4 text-slate-500" />
          ) : (
            <ChevronRight className="h-4 w-4 text-slate-500" />
          )}
        </button>

        {auditExpanded && (
          <div className="divide-y divide-slate-100 border-t border-slate-200">
            {report.claims.length === 0 ? (
              <p className="px-4 py-3 text-xs text-slate-500">No structured claims returned.</p>
            ) : (
              report.claims.map((claim) => (
                <div key={claim.claim_id} className="space-y-2 px-4 py-3">
                  <div className="flex flex-wrap items-start justify-between gap-2">
                    <div className="flex items-center gap-2">
                      <span className="rounded bg-slate-100 px-1.5 py-0.5 font-mono text-xs font-semibold text-slate-700">
                        {claim.claim_id}
                      </span>
                      <span
                        className={`rounded-full px-2.5 py-0.5 text-xs font-medium ${STATUS_BADGE_STYLES[claim.status]}`}
                      >
                        {claim.status}
                      </span>
                    </div>
                  </div>

                  <p className="text-sm text-slate-900">{claim.statement}</p>
                  <p className="text-xs text-slate-600">{claim.rationale}</p>

                  {claim.evidence_chunk_ids.length > 0 && (
                    <div className="flex flex-wrap gap-1.5 pt-1">
                      {claim.evidence_chunk_ids.map((chunkId) => {
                        const cit = citationMap.get(chunkId);
                        if (!cit) {
                          return (
                            <span
                              key={chunkId}
                              className="rounded border border-slate-200 bg-slate-50 px-2 py-0.5 font-mono text-[11px] text-slate-600"
                            >
                              {chunkId}
                            </span>
                          );
                        }

                        const label = `${cit.paper_id} · p.${cit.page_number} (${cit.section})`;
                        const url = citationUrl(cit);
                        return url ? (
                          <a
                            key={chunkId}
                            href={url}
                            target="_blank"
                            rel="noreferrer"
                            title={`${cit.title} [${cit.chunk_id}]`}
                            className="inline-flex items-center gap-1 rounded border border-slate-200 bg-slate-50 px-2 py-0.5 text-[11px] text-blue-700 hover:bg-blue-50"
                          >
                            <span>{label}</span>
                            <ExternalLink className="h-3 w-3" />
                          </a>
                        ) : (
                          <span
                            key={chunkId}
                            title={`${cit.title} [${cit.chunk_id}]`}
                            className="rounded border border-slate-200 bg-slate-50 px-2 py-0.5 text-[11px] text-slate-700"
                          >
                            {label}
                          </span>
                        );
                      })}
                    </div>
                  )}
                </div>
              ))
            )}
          </div>
        )}
      </div>

      {/* Expandable Full Citations Inventory */}
      <div className="rounded-xl border border-slate-200 bg-white shadow-xs">
        <button
          type="button"
          onClick={() => setSourcesExpanded((prev) => !prev)}
          className="flex w-full items-center justify-between px-4 py-3 text-left text-sm font-semibold text-slate-900 hover:bg-slate-50"
        >
          <span>Retrieved Source Chunks ({report.citations.length})</span>
          {sourcesExpanded ? (
            <ChevronDown className="h-4 w-4 text-slate-500" />
          ) : (
            <ChevronRight className="h-4 w-4 text-slate-500" />
          )}
        </button>

        {sourcesExpanded && (
          <div className="divide-y divide-slate-100 border-t border-slate-200">
            {report.citations.map((cit) => (
              <div
                key={cit.chunk_id}
                className="flex flex-wrap items-center justify-between gap-2 px-4 py-2.5 text-xs"
              >
                <div>
                  <span className="font-medium text-slate-900">{cit.title}</span>
                  <span className="ml-2 text-slate-500">
                    {cit.paper_id} &bull; {cit.section} &bull; p.{cit.page_number}
                  </span>
                </div>
                <div className="flex items-center gap-2">
                  <code className="rounded bg-slate-100 px-1.5 py-0.5 text-[11px] text-slate-700">
                    {cit.chunk_id}
                  </code>
                  {citationUrl(cit) && (
                    <a
                      href={citationUrl(cit)}
                      target="_blank"
                      rel="noreferrer"
                      className="inline-flex items-center gap-1 text-blue-700 hover:underline"
                    >
                      Open source
                      <ExternalLink className="h-3 w-3" />
                    </a>
                  )}
                </div>
              </div>
            ))}
          </div>
        )}
      </div>
    </section>
  );
}

