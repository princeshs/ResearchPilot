import { useMemo, useState } from "react";
import {
  AlertTriangle,
  BookOpen,
  ChevronDown,
  ChevronRight,
  ExternalLink,
  Network,
  ShieldAlert,
  ShieldCheck,
  X,
} from "lucide-react";
import type {
  CitationEntry,
  FinalResearchReport,
  HealthResponse,
  NodeChunkPreview,
  RetrievalSelection,
  VerificationStatus,
} from "../types/api";
import { buildCitationUrl } from "../utils/citations";

export type EvidenceTab = "claims" | "sources" | "graph";

interface RightEvidencePanelProps {
  report: FinalResearchReport | null;
  health: HealthResponse | null;
  retrievalSelection: RetrievalSelection;
  activeTab: EvidenceTab;
  onTabChange: (tab: EvidenceTab) => void;
  selectedChunkId: string | null;
  onSelectChunkId: (chunkId: string | null) => void;
  topChunksPreview: NodeChunkPreview[];
  onCloseMobile?: () => void;
}

const STATUS_BADGE_CLASSES: Record<VerificationStatus, string> = {
  Supported:
    "border-emerald-500/30 bg-emerald-500/12 text-emerald-700 dark:text-emerald-300",
  "Partially Supported":
    "border-amber-500/35 bg-amber-500/12 text-amber-800 dark:text-amber-300",
  Unsupported:
    "border-orange-500/40 bg-orange-500/12 text-orange-800 dark:text-orange-300",
  Contradicted:
    "border-red-500/45 bg-red-500/12 text-red-700 dark:text-red-300",
};

const ALL_STATUSES: VerificationStatus[] = [
  "Supported",
  "Partially Supported",
  "Unsupported",
  "Contradicted",
];

export function RightEvidencePanel({
  report,
  health,
  retrievalSelection,
  activeTab,
  onTabChange,
  selectedChunkId,
  onSelectChunkId,
  topChunksPreview,
  onCloseMobile,
}: RightEvidencePanelProps) {
  const [statusFilter, setStatusFilter] = useState<VerificationStatus | "ALL">("ALL");
  const [expandedClaims, setExpandedClaims] = useState<Set<string>>(new Set());

  const citationMap = useMemo(() => {
    const map = new Map<string, CitationEntry>();
    if (report) {
      for (const c of report.citations) {
        map.set(c.chunk_id, c);
      }
    }
    return map;
  }, [report]);

  const scoreByChunkId = useMemo(() => {
    const map = new Map<string, number>();
    for (const preview of topChunksPreview) {
      map.set(preview.chunk_id, preview.score);
    }
    return map;
  }, [topChunksPreview]);

  const filteredClaims = useMemo(() => {
    if (!report) return [];
    if (statusFilter === "ALL") return report.claims;
    return report.claims.filter((c) => c.status === statusFilter);
  }, [report, statusFilter]);

  const toggleClaim = (claimId: string) => {
    setExpandedClaims((prev) => {
      const next = new Set(prev);
      if (next.has(claimId)) {
        next.delete(claimId);
      } else {
        next.add(claimId);
      }
      return next;
    });
  };

  const handleInspectChunk = (chunkId: string) => {
    onSelectChunkId(chunkId);
    onTabChange("sources");
  };

  return (
    <div className="flex h-full flex-col bg-[var(--rp-surface)] text-[var(--rp-text)]">
      {/* Header & Tabs */}
      <div className="border-b border-[var(--rp-border)] px-4 py-3">
        <div className="flex items-center justify-between gap-2">
          <h2 className="font-display text-sm font-semibold">Evidence &amp; Verification</h2>
          {onCloseMobile && (
            <button
              type="button"
              onClick={onCloseMobile}
              aria-label="Close evidence panel"
              className="rounded-md p-1 text-[var(--rp-text-secondary)] hover:bg-[var(--rp-surface-subtle)] hover:text-[var(--rp-text)] lg:hidden"
            >
              <X className="h-4 w-4" />
            </button>
          )}
        </div>

        <div role="tablist" aria-label="Evidence panel sections" className="mt-2.5 grid grid-cols-3 gap-1 rounded-lg border border-[var(--rp-border)] bg-[var(--rp-bg)] p-1">
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === "claims"}
            onClick={() => onTabChange("claims")}
            className={`rounded-md px-2 py-1 text-xs font-medium transition-colors ${
              activeTab === "claims"
                ? "bg-[var(--rp-surface)] text-[var(--rp-text)] shadow-2xs"
                : "text-[var(--rp-text-secondary)] hover:text-[var(--rp-text)]"
            }`}
          >
            Claims{report ? ` (${report.claims.length})` : ""}
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === "sources"}
            onClick={() => onTabChange("sources")}
            className={`rounded-md px-2 py-1 text-xs font-medium transition-colors ${
              activeTab === "sources"
                ? "bg-[var(--rp-surface)] text-[var(--rp-text)] shadow-2xs"
                : "text-[var(--rp-text-secondary)] hover:text-[var(--rp-text)]"
            }`}
          >
            Sources{report ? ` (${report.citations.length})` : ""}
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === "graph"}
            onClick={() => onTabChange("graph")}
            className={`rounded-md px-2 py-1 text-xs font-medium transition-colors ${
              activeTab === "graph"
                ? "bg-[var(--rp-surface)] text-[var(--rp-text)] shadow-2xs"
                : "text-[var(--rp-text-secondary)] hover:text-[var(--rp-text)]"
            }`}
          >
            GraphRAG
          </button>
        </div>
      </div>

      {/* Panel Body */}
      <div className="flex-1 overflow-y-auto p-4">
        {activeTab === "claims" && (
          <div className="space-y-3">
            {/* Verification Disclaimer */}
            <div className="flex items-start gap-2 rounded-lg border border-[var(--rp-border)] bg-[var(--rp-bg)] p-2.5 text-[11px] leading-relaxed text-[var(--rp-text-secondary)]">
              <ShieldAlert className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[#6366F1]" />
              <span>
                LLM verification checks alignment strictly against retrieved chunks and is{" "}
                <strong className="font-medium text-[var(--rp-text)]">not</strong> a guarantee of
                universal factual correctness. Inspect linked pages directly.
              </span>
            </div>

            {!report ? (
              <div className="rounded-lg border border-dashed border-[var(--rp-border)] bg-[var(--rp-bg)] p-6 text-center text-xs text-[var(--rp-text-secondary)]">
                <ShieldCheck className="mx-auto mb-2 h-5 w-5 opacity-60" />
                Run a research query to inspect claim-by-claim verification audits.
              </div>
            ) : (
              <>
                {/* Verification Counts & Filters */}
                <div className="flex flex-wrap gap-1.5">
                  <button
                    type="button"
                    onClick={() => setStatusFilter("ALL")}
                    className={`rounded-full border px-2.5 py-0.5 text-[11px] font-medium transition-colors ${
                      statusFilter === "ALL"
                        ? "border-[#6366F1] bg-[#6366F1] text-white"
                        : "border-[var(--rp-border)] bg-[var(--rp-bg)] text-[var(--rp-text-secondary)]"
                    }`}
                  >
                    All ({report.verification_summary.total_claims})
                  </button>
                  {ALL_STATUSES.map((status) => {
                    const count =
                      status === "Supported"
                        ? report.verification_summary.supported
                        : status === "Partially Supported"
                          ? report.verification_summary.partially_supported
                          : status === "Unsupported"
                            ? report.verification_summary.unsupported
                            : report.verification_summary.contradicted;
                    const active = statusFilter === status;
                    return (
                      <button
                        key={status}
                        type="button"
                        onClick={() => setStatusFilter(active ? "ALL" : status)}
                        className={`rounded-full border px-2.5 py-0.5 text-[11px] font-medium transition-opacity ${
                          STATUS_BADGE_CLASSES[status]
                        } ${active ? "ring-2 ring-[#6366F1]/40" : "opacity-90 hover:opacity-100"}`}
                      >
                        {status}: {count}
                      </button>
                    );
                  })}
                </div>

                {/* Claim List */}
                {filteredClaims.length === 0 ? (
                  <p className="py-4 text-center text-xs text-[var(--rp-text-secondary)]">
                    No claims match the selected filter.
                  </p>
                ) : (
                  <div className="space-y-2.5">
                    {filteredClaims.map((claim) => {
                      const isFlagged =
                        claim.status === "Unsupported" || claim.status === "Contradicted";
                      const isExpanded = expandedClaims.has(claim.claim_id) || isFlagged;

                      return (
                        <div
                          key={claim.claim_id}
                          className={`rounded-lg border p-3 ${
                            isFlagged
                              ? claim.status === "Contradicted"
                                ? "border-red-500/40 bg-red-500/5"
                                : "border-orange-500/40 bg-orange-500/5"
                              : "border-[var(--rp-border)] bg-[var(--rp-bg)]"
                          }`}
                        >
                          <button
                            type="button"
                            onClick={() => toggleClaim(claim.claim_id)}
                            aria-expanded={isExpanded}
                            className="flex w-full items-start justify-between gap-2 text-left"
                          >
                            <div className="flex flex-wrap items-center gap-1.5">
                              <span className="rounded border border-[var(--rp-border)] bg-[var(--rp-surface)] px-1.5 py-0.5 font-mono text-[11px] font-semibold">
                                {claim.claim_id}
                              </span>
                              <span
                                className={`rounded-full border px-2 py-0.5 text-[11px] font-medium ${STATUS_BADGE_CLASSES[claim.status]}`}
                              >
                                {claim.status}
                              </span>
                            </div>
                            {isExpanded ? (
                              <ChevronDown className="mt-0.5 h-4 w-4 shrink-0 text-[var(--rp-text-secondary)]" />
                            ) : (
                              <ChevronRight className="mt-0.5 h-4 w-4 shrink-0 text-[var(--rp-text-secondary)]" />
                            )}
                          </button>

                          <p className="mt-2 text-xs leading-relaxed text-[var(--rp-text)]">
                            {claim.statement}
                          </p>

                          {isFlagged && (
                            <div className="mt-2 flex items-start gap-1.5 rounded-md border border-orange-500/30 bg-orange-500/10 px-2 py-1.5 text-[11px] text-orange-800 dark:text-orange-200">
                              <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0" />
                              <span>
                                {claim.status === "Contradicted"
                                  ? "Warning: Retrieved evidence contradicts part of this claim."
                                  : "Warning: Insufficient retrieved chunk evidence for this claim."}
                              </span>
                            </div>
                          )}

                          {isExpanded && (
                            <div className="mt-2.5 space-y-2 border-t border-[var(--rp-border)] pt-2">
                              <p className="text-[11px] leading-relaxed text-[var(--rp-text-secondary)]">
                                {claim.rationale}
                              </p>

                              {claim.suggested_followup_query && (
                                <p className="font-mono text-[10px] text-[var(--rp-text-secondary)]">
                                  Follow-up: {claim.suggested_followup_query}
                                </p>
                              )}

                              {claim.evidence_chunk_ids.length > 0 && (
                                <div className="flex flex-wrap gap-1.5">
                                  {claim.evidence_chunk_ids.map((cid) => {
                                    const cit = citationMap.get(cid);
                                    return (
                                      <button
                                        key={cid}
                                        type="button"
                                        onClick={() => handleInspectChunk(cid)}
                                        className="rounded border border-[var(--rp-border)] bg-[var(--rp-surface)] px-2 py-0.5 font-mono text-[10px] text-[#6366F1] hover:border-[#6366F1]"
                                        title={cit ? `${cit.title} (p.${cit.page_number})` : cid}
                                      >
                                        {cit ? `${cit.paper_id} · p.${cit.page_number}` : cid}
                                      </button>
                                    );
                                  })}
                                </div>
                              )}
                            </div>
                          )}
                        </div>
                      );
                    })}
                  </div>
                )}
              </>
            )}
          </div>
        )}

        {activeTab === "sources" && (
          <div className="space-y-2.5">
            {!report ? (
              <div className="rounded-lg border border-dashed border-[var(--rp-border)] bg-[var(--rp-bg)] p-6 text-center text-xs text-[var(--rp-text-secondary)]">
                <BookOpen className="mx-auto mb-2 h-5 w-5 opacity-60" />
                Retrieved paper sections, chunk IDs, and PDF page links appear here after synthesis.
              </div>
            ) : report.citations.length === 0 ? (
              <p className="py-4 text-center text-xs text-[var(--rp-text-secondary)]">
                No source citations were returned for this query.
              </p>
            ) : (
              <>
                {selectedChunkId && (
                  <div className="flex items-center justify-between rounded-lg border border-[#6366F1]/40 bg-[#6366F1]/8 px-2.5 py-1.5 text-[11px]">
                    <span className="truncate font-mono text-[#6366F1]">
                      Focused: {selectedChunkId}
                    </span>
                    <button
                      type="button"
                      onClick={() => onSelectChunkId(null)}
                      className="ml-2 text-[var(--rp-text-secondary)] hover:text-[var(--rp-text)]"
                    >
                      Clear
                    </button>
                  </div>
                )}

                {report.citations.map((cit) => {
                  const url = buildCitationUrl(cit);
                  const isSelected = selectedChunkId === cit.chunk_id;
                  const score = scoreByChunkId.get(cit.chunk_id);
                  return (
                    <div
                      key={cit.chunk_id}
                      id={`source-card-${cit.chunk_id}`}
                      className={`rounded-lg border p-3 transition-colors ${
                        isSelected
                          ? "border-[#6366F1] bg-[#6366F1]/8 ring-1 ring-[#6366F1]/30"
                          : "border-[var(--rp-border)] bg-[var(--rp-bg)]"
                      }`}
                    >
                      <div className="text-xs font-semibold leading-snug text-[var(--rp-text)]">
                        {cit.title}
                      </div>
                      <div className="mt-1 flex flex-wrap items-center gap-x-2 gap-y-0.5 text-[11px] text-[var(--rp-text-secondary)]">
                        <span className="font-mono">{cit.paper_id}</span>
                        <span>&middot;</span>
                        <span>p.{cit.page_number}</span>
                        <span>&middot;</span>
                        <span>{cit.section}</span>
                      </div>
                      <div className="mt-2 flex flex-wrap items-center justify-between gap-2">
                        <code className="rounded border border-[var(--rp-border)] bg-[var(--rp-surface)] px-1.5 py-0.5 text-[10px] text-[var(--rp-text-secondary)]">
                          {cit.chunk_id}
                        </code>
                        <div className="flex items-center gap-2">
                          {typeof score === "number" && (
                            <span className="font-mono text-[10px] text-[#14B8A6]">
                              score {score.toFixed(3)}
                            </span>
                          )}
                          {url && (
                            <a
                              href={url}
                              target="_blank"
                              rel="noreferrer"
                              className="inline-flex items-center gap-1 text-[11px] font-medium text-[#6366F1] hover:underline"
                            >
                              PDF p.{cit.page_number}
                              <ExternalLink className="h-3 w-3" />
                            </a>
                          )}
                        </div>
                      </div>
                    </div>
                  );
                })}
              </>
            )}
          </div>
        )}

        {activeTab === "graph" && (
          <div className="space-y-3 text-xs">
            <div className="rounded-lg border border-[var(--rp-border)] bg-[var(--rp-bg)] p-3.5">
              <div className="flex items-center gap-2">
                <Network className="h-4 w-4 text-[#14B8A6]" />
                <span className="font-display text-sm font-semibold">Neo4j GraphRAG Integration</span>
              </div>
              <div className="mt-2 flex items-center gap-2">
                <span
                  className={`inline-flex items-center gap-1 rounded-full border px-2 py-0.5 font-mono text-[11px] ${
                    health?.graph_configured
                      ? "border-[#14B8A6]/40 bg-[#14B8A6]/12 text-[#0F766E] dark:text-[#14B8A6]"
                      : "border-[var(--rp-border)] bg-[var(--rp-surface)] text-[var(--rp-text-secondary)]"
                  }`}
                >
                  {health?.graph_configured ? "Neo4j Enabled on Backend" : "Neo4j Not Configured"}
                </span>
                {retrievalSelection === "graph_rag" && (
                  <span className="rounded-full bg-[#6366F1]/12 px-2 py-0.5 font-mono text-[11px] text-[#6366F1]">
                    Active Mode: E5
                  </span>
                )}
              </div>
              <p className="mt-2.5 leading-relaxed text-[var(--rp-text-secondary)]">
                When Neo4j is configured and <span className="font-mono">GraphRAG (E5)</span> is
                selected, the Researcher node expands retrieval candidates using Neo4j scientific
                relationships (<span className="font-mono">PROPOSES</span>,{" "}
                <span className="font-mono">EVALUATED_ON</span>,{" "}
                <span className="font-mono">REPORTS_METRIC</span>,{" "}
                <span className="font-mono">CITES</span>) before Cross-Encoder reranking.
              </p>
            </div>

            <div className="rounded-lg border border-dashed border-[var(--rp-border)] bg-[var(--rp-bg)] p-3.5 text-[11px] leading-relaxed text-[var(--rp-text-secondary)]">
              <div className="font-semibold text-[var(--rp-text)]">
                Interactive Node/Edge Inspector Unavailable
              </div>
              <p className="mt-1">
                The current FastAPI backend exposes <span className="font-mono">graph_configured</span>{" "}
                via <span className="font-mono">GET /api/health</span> and chunk citations in the
                final report, without an endpoint returning raw Neo4j graph nodes or edges.
                Per grounded-UI policy, synthetic graph nodes are never fabricated.
              </p>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}

