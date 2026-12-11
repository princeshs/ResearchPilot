import { useState } from "react";
import {
  AlertCircle,
  ArrowRight,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Circle,
  Clock,
  FileCheck2,
  Loader2,
  RotateCcw,
} from "lucide-react";
import type { NodeName, NodeTransitionEvent } from "../types/api";

type WorkflowStepId = NodeName | "final_report";
type VisualStageStatus = "pending" | "active" | "retrying" | "completed" | "failed";

interface WorkflowStageDef {
  id: WorkflowStepId;
  title: string;
  subtitle: string;
}

const WORKFLOW_STAGES: WorkflowStageDef[] = [
  { id: "planner", title: "Planner", subtitle: "Query subtasks" },
  { id: "researcher", title: "Researcher", subtitle: "Qdrant + GraphRAG" },
  { id: "writer", title: "Analyst & Writer", subtitle: "Cited synthesis" },
  { id: "verifier", title: "Verifier", subtitle: "4-status audit" },
  { id: "final_report", title: "Final Report", subtitle: "Verified output" },
];

interface WorkflowVisualizerProps {
  isStreaming: boolean;
  activeNode: NodeName | null;
  failedNode: NodeName | null;
  completedNodes: Set<NodeName>;
  hasReport: boolean;
  iterationCount: number;
  maxIterations: number;
  elapsedMs: number | null;
  lastEvents: Partial<Record<NodeName, NodeTransitionEvent>>;
  nodeHistory: NodeTransitionEvent[];
  streamError: string | null;
}

function formatDuration(ms: number | null): string {
  if (ms === null || ms < 0) return "—";
  if (ms < 1000) return `${ms}ms`;
  const secs = ms / 1000;
  if (secs < 60) return `${secs.toFixed(1)}s`;
  const mins = Math.floor(secs / 60);
  const rem = Math.round(secs % 60);
  return `${mins}m ${rem}s`;
}

export function WorkflowVisualizer({
  isStreaming,
  activeNode,
  failedNode,
  completedNodes,
  hasReport,
  iterationCount,
  maxIterations,
  elapsedMs,
  lastEvents,
  nodeHistory,
  streamError,
}: WorkflowVisualizerProps) {
  const [traceOpen, setTraceOpen] = useState(false);

  const getStatus = (stepId: WorkflowStepId): VisualStageStatus => {
    if (stepId === "final_report") {
      if (hasReport && !isStreaming) return "completed";
      if (streamError && !hasReport) return failedNode === null ? "failed" : "pending";
      if (isStreaming && completedNodes.has("verifier") && activeNode === null) return "active";
      return "pending";
    }
    if (streamError && failedNode === stepId) return "failed";
    if (isStreaming && activeNode === stepId) {
      return iterationCount > 0 && stepId === "researcher" ? "retrying" : "active";
    }
    if (completedNodes.has(stepId)) return "completed";
    return "pending";
  };

  const getTelemetryLine = (stepId: WorkflowStepId): string | null => {
    if (stepId === "final_report") {
      if (!hasReport) return null;
      return `Done (${iterationCount} retry)`;
    }
    const ev = lastEvents[stepId];
    if (!ev) return null;
    if (stepId === "planner" && ev.subtasks) {
      return `${ev.subtasks.length} subtask(s)`;
    }
    if (stepId === "researcher" && typeof ev.retrieved_count === "number") {
      return `${ev.retrieved_count} chunk(s)`;
    }
    if (stepId === "writer" && typeof ev.claims_count === "number") {
      return `${ev.claims_count} claim(s)`;
    }
    if (stepId === "verifier" && ev.verification_summary) {
      const s = ev.verification_summary;
      return ev.should_retry
        ? `Retry (${s.unsupported + s.contradicted} flagged)`
        : `${s.supported}/${s.total_claims} Supported`;
    }
    return null;
  };

  const verifierEvent = lastEvents.verifier;
  const retryActive =
    (isStreaming && iterationCount > 0 && activeNode === "researcher") ||
    Boolean(verifierEvent?.should_retry);

  return (
    <section
      aria-label="Multi-agent workflow execution"
      className="no-print rounded-xl border border-[var(--rp-border)] bg-[var(--rp-surface)] p-4"
    >
      <div className="flex flex-wrap items-center justify-between gap-2 pb-3">
        <div className="flex items-center gap-2">
          <h2 className="font-display text-sm font-semibold text-[var(--rp-text)]">
            LangGraph Agent Pipeline
          </h2>
          {isStreaming && (
            <span className="inline-flex items-center gap-1 rounded-full bg-[#6366F1]/12 px-2 py-0.5 font-mono text-[11px] font-medium text-[#6366F1]">
              <Loader2 className="h-3 w-3 animate-spin" />
              Streaming SSE
            </span>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-2 font-mono text-[11px] text-[var(--rp-text-secondary)]">
          <span className="inline-flex items-center gap-1 rounded-md border border-[var(--rp-border)] bg-[var(--rp-bg)] px-2 py-0.5">
            <RotateCcw className="h-3 w-3 text-[#6366F1]" />
            Iter {iterationCount}/{maxIterations}
          </span>
          <span className="inline-flex items-center gap-1 rounded-md border border-[var(--rp-border)] bg-[var(--rp-bg)] px-2 py-0.5">
            <Clock className="h-3 w-3 text-[#14B8A6]" />
            {formatDuration(elapsedMs)}
          </span>
          {nodeHistory.length > 0 && (
            <button
              type="button"
              onClick={() => setTraceOpen((prev) => !prev)}
              aria-expanded={traceOpen}
              className="inline-flex items-center gap-1 rounded-md border border-[var(--rp-border)] bg-[var(--rp-bg)] px-2 py-0.5 text-[var(--rp-text)] hover:border-[#6366F1]/50"
            >
              Trace ({nodeHistory.length})
              {traceOpen ? <ChevronUp className="h-3 w-3" /> : <ChevronDown className="h-3 w-3" />}
            </button>
          )}
        </div>
      </div>

      {/* Node Stage Row */}
      <div className="grid grid-cols-1 gap-2 sm:grid-cols-2 lg:grid-cols-5">
        {WORKFLOW_STAGES.map((stage, idx) => {
          const status = getStatus(stage.id);
          const detail = getTelemetryLine(stage.id);

          const cardStyles: Record<VisualStageStatus, string> = {
            pending:
              "border-[var(--rp-border)] bg-[var(--rp-bg)]/60 text-[var(--rp-text-secondary)]",
            active:
              "border-[#6366F1] bg-[#6366F1]/8 text-[var(--rp-text)] ring-1 ring-[#6366F1]/25",
            retrying:
              "border-amber-500/70 bg-amber-500/10 text-[var(--rp-text)] ring-1 ring-amber-500/20",
            completed:
              "border-[#14B8A6]/45 bg-[#14B8A6]/8 text-[var(--rp-text)]",
            failed:
              "border-red-500/60 bg-red-500/10 text-red-700 dark:text-red-300",
          };

          return (
            <div key={stage.id} className="relative flex items-stretch gap-1.5">
              <div
                className={`flex-1 rounded-lg border p-2.5 transition-colors ${cardStyles[status]}`}
              >
                <div className="flex items-center justify-between gap-1.5">
                  <span className="font-display text-xs font-semibold text-[var(--rp-text)]">
                    {stage.title}
                  </span>
                  {status === "active" && (
                    <Loader2 className="h-3.5 w-3.5 shrink-0 animate-spin text-[#6366F1]" />
                  )}
                  {status === "retrying" && (
                    <RotateCcw className="h-3.5 w-3.5 shrink-0 animate-spin text-amber-500" />
                  )}
                  {status === "completed" &&
                    (stage.id === "final_report" ? (
                      <FileCheck2 className="h-3.5 w-3.5 shrink-0 text-[#14B8A6]" />
                    ) : (
                      <CheckCircle2 className="h-3.5 w-3.5 shrink-0 text-[#14B8A6]" />
                    ))}
                  {status === "failed" && (
                    <AlertCircle className="h-3.5 w-3.5 shrink-0 text-red-500" />
                  )}
                  {status === "pending" && (
                    <Circle className="h-3.5 w-3.5 shrink-0 text-[var(--rp-border)]" />
                  )}
                </div>
                <p className="mt-0.5 text-[11px] text-[var(--rp-text-secondary)]">
                  {stage.subtitle}
                </p>
                {detail && (
                  <p className="mt-1.5 font-mono text-[11px] font-medium text-[var(--rp-text)]">
                    {detail}
                  </p>
                )}
              </div>

              {idx < WORKFLOW_STAGES.length - 1 && (
                <div className="hidden items-center text-[var(--rp-text-secondary)] lg:flex">
                  <ArrowRight className="h-3.5 w-3.5" aria-hidden="true" />
                </div>
              )}
            </div>
          );
        })}
      </div>

      {/* Explicit Verification Retry Loop Indicator */}
      <div
        className={`mt-2.5 flex flex-wrap items-center justify-between gap-2 rounded-lg border px-3 py-1.5 text-[11px] ${
          retryActive
            ? "border-amber-500/40 bg-amber-500/10 text-amber-800 dark:text-amber-300"
            : "border-dashed border-[var(--rp-border)] bg-[var(--rp-bg)] text-[var(--rp-text-secondary)]"
        }`}
      >
        <span className="inline-flex items-center gap-1.5">
          <RotateCcw className="h-3 w-3 shrink-0" />
          <span>
            Verification loop: <span className="font-mono">Verifier &rarr; Researcher</span>
            {retryActive
              ? " active (re-retrieving follow-up evidence for flagged claims)"
              : " triggers if Unsupported or Contradicted claims exist (iter < 2)"}
          </span>
        </span>
        {verifierEvent?.pending_followup_queries &&
          verifierEvent.pending_followup_queries.length > 0 && (
            <span className="font-mono text-[10px]">
              Next query: {verifierEvent.pending_followup_queries[0]}
            </span>
          )}
      </div>

      {/* Expandable Raw SSE Event Details */}
      {traceOpen && nodeHistory.length > 0 && (
        <div className="mt-3 space-y-2 border-t border-[var(--rp-border)] pt-3">
          {lastEvents.planner?.subtasks && lastEvents.planner.subtasks.length > 0 && (
            <div className="rounded-lg border border-[var(--rp-border)] bg-[var(--rp-bg)] p-2.5 text-xs">
              <div className="font-mono text-[11px] font-semibold text-[var(--rp-text)]">
                Planner Subtasks ({lastEvents.planner.subtasks.length})
              </div>
              <ul className="mt-1 space-y-1 text-[11px] text-[var(--rp-text-secondary)]">
                {lastEvents.planner.subtasks.map((st) => (
                  <li key={st.subtask_id}>
                    <span className="font-mono text-[#6366F1]">{st.subtask_id}:</span>{" "}
                    {st.search_query}
                  </li>
                ))}
              </ul>
            </div>
          )}
          <div className="flex flex-wrap gap-1.5 font-mono text-[11px] text-[var(--rp-text-secondary)]">
            {nodeHistory.map((ev, i) => (
              <span
                key={`${ev.node}-${i}`}
                className="rounded border border-[var(--rp-border)] bg-[var(--rp-bg)] px-2 py-0.5"
              >
                #{i + 1} {ev.node}
                {typeof ev.iteration === "number" ? ` (iter ${ev.iteration})` : ""}
              </span>
            ))}
          </div>
        </div>
      )}

      {streamError && (
        <div
          role="alert"
          className="mt-3 flex items-start gap-2 rounded-lg border border-red-500/40 bg-red-500/10 px-3 py-2 text-xs text-red-700 dark:text-red-300"
        >
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
          <span>{streamError}</span>
        </div>
      )}
    </section>
  );
}

