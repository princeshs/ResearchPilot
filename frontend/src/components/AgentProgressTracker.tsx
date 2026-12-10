import type { FormEvent } from "react";
import { CheckCircle2, Circle, Loader2, Play, RotateCcw, Square } from "lucide-react";
import type { NodeName, NodeTransitionEvent, RetrievalMode } from "../types/api";

export type StageStatus = "pending" | "active" | "completed" | "retrying";

interface AgentStageMeta {
  id: NodeName;
  label: string;
  subtitle: string;
}

const STAGES: AgentStageMeta[] = [
  { id: "planner", label: "1. Planner", subtitle: "Decomposes query into subtasks" },
  { id: "researcher", label: "2. Researcher", subtitle: "Qdrant Hybrid + Rerank retrieval" },
  { id: "writer", label: "3. Analyst & Writer", subtitle: "Drafts cited claims & report" },
  { id: "verifier", label: "4. Verifier", subtitle: "Audits claims into 4 statuses" },
];

const SAMPLE_QUERIES = [
  "Compare the architecture and training objectives of BERT and T5.",
  "How does scaled dot-product attention work and why is it scaled by sqrt(d_k)?",
];

interface AgentProgressTrackerProps {
  query: string;
  onQueryChange: (value: string) => void;
  retrievalMode: RetrievalMode | "graph_rag";
  onRetrievalModeChange: (mode: RetrievalMode | "graph_rag") => void;
  graphConfigured: boolean;
  isStreaming: boolean;
  onSubmitQuery: () => void;
  onCancelStream: () => void;
  activeNode: NodeName | null;
  completedNodes: Set<NodeName>;
  iterationCount: number;
  maxIterations: number;
  lastEvents: Partial<Record<NodeName, NodeTransitionEvent>>;
  streamError: string | null;
}

export function AgentProgressTracker({
  query,
  onQueryChange,
  retrievalMode,
  graphConfigured,
  onRetrievalModeChange,
  isStreaming,
  onSubmitQuery,
  onCancelStream,
  activeNode,
  completedNodes,
  iterationCount,
  maxIterations,
  lastEvents,
  streamError,
}: AgentProgressTrackerProps) {
  const handleSubmit = (e: FormEvent) => {
    e.preventDefault();
    if (!query.trim() || isStreaming) {
      return;
    }
    onSubmitQuery();
  };

  const getStageStatus = (stageId: NodeName): StageStatus => {
    if (isStreaming && activeNode === stageId) {
      return iterationCount > 0 && stageId === "researcher" ? "retrying" : "active";
    }
    if (completedNodes.has(stageId)) {
      return "completed";
    }
    return "pending";
  };

  const getStageDetail = (stageId: NodeName): string | null => {
    const ev = lastEvents[stageId];
    if (!ev) {
      return null;
    }
    if (stageId === "planner" && ev.subtasks) {
      return `${ev.subtasks.length} subtask(s)`;
    }
    if (stageId === "researcher" && typeof ev.retrieved_count === "number") {
      return `${ev.retrieved_count} unique chunk(s)`;
    }
    if (stageId === "writer" && typeof ev.claims_count === "number") {
      return `${ev.claims_count} claim(s) drafted`;
    }
    if (stageId === "verifier" && ev.verification_summary) {
      const s = ev.verification_summary;
      return ev.should_retry
        ? `Retrying (${s.unsupported + s.contradicted} flagged)`
        : `${s.supported}/${s.total_claims} Supported`;
    }
    return null;
  };

  return (
    <section className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs">
      <div className="flex flex-wrap items-center justify-between gap-2 pb-3">
        <div>
          <h2 className="text-sm font-semibold text-slate-900">Live Agent Progress Tracker</h2>
          <p className="text-xs text-slate-500">
            Streams LangGraph state transitions via Server-Sent Events (`POST /api/research/stream`).
          </p>
        </div>

        <div className="flex items-center gap-2 text-xs">
          <span className="rounded-full bg-slate-100 px-2.5 py-1 font-medium text-slate-700">
            Iteration: {iterationCount} / {maxIterations}
          </span>
        </div>
      </div>

      <form onSubmit={handleSubmit} className="space-y-2.5">
        <div className="flex flex-col gap-2 sm:flex-row">
          <input
            type="text"
            value={query}
            onChange={(e) => onQueryChange(e.target.value)}
            disabled={isStreaming}
            placeholder="Ask a multi-paper scientific question..."
            className="flex-1 rounded-lg border border-slate-300 px-3 py-2 text-sm text-slate-900 placeholder:text-slate-400 focus:border-slate-500 focus:outline-none disabled:bg-slate-100"
          />

          <select
            value={retrievalMode}
            onChange={(e) => onRetrievalModeChange(e.target.value as RetrievalMode | "graph_rag")}
            disabled={isStreaming}
            aria-label="Retrieval mode"
            className="rounded-lg border border-slate-300 bg-white px-2.5 py-2 text-sm text-slate-700 focus:border-slate-500 focus:outline-none disabled:bg-slate-100"
          >
            <option value="hybrid_rerank">Hybrid + Rerank (E3)</option>
            {graphConfigured && <option value="graph_rag">GraphRAG (E5)</option>}
            <option value="hybrid">Hybrid RRF (E2)</option>
            <option value="vector_only">Vector Only (E1)</option>
          </select>

          {isStreaming ? (
            <button
              type="button"
              onClick={onCancelStream}
              className="inline-flex items-center justify-center gap-1.5 rounded-lg bg-rose-600 px-4 py-2 text-sm font-medium text-white hover:bg-rose-700"
            >
              <Square className="h-4 w-4" />
              Stop
            </button>
          ) : (
            <button
              type="submit"
              disabled={!query.trim()}
              className="inline-flex items-center justify-center gap-1.5 rounded-lg bg-blue-600 px-4 py-2 text-sm font-medium text-white hover:bg-blue-700 disabled:cursor-not-allowed disabled:opacity-50"
            >
              <Play className="h-4 w-4" />
              Run Research
            </button>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          <span className="text-xs text-slate-400">Examples:</span>
          {SAMPLE_QUERIES.map((sample) => (
            <button
              key={sample}
              type="button"
              disabled={isStreaming}
              onClick={() => onQueryChange(sample)}
              className="rounded-md border border-slate-200 bg-slate-50 px-2 py-0.5 text-left text-xs text-slate-600 hover:bg-slate-100 disabled:opacity-50"
            >
              {sample}
            </button>
          ))}
        </div>
      </form>

      <div className="mt-4 grid grid-cols-1 gap-2.5 sm:grid-cols-2 lg:grid-cols-4">
        {STAGES.map((stage) => {
          const status = getStageStatus(stage.id);
          const detail = getStageDetail(stage.id);

          const cardClass =
            status === "active" || status === "retrying"
              ? "border-blue-400 bg-blue-50/70"
              : status === "completed"
                ? "border-emerald-200 bg-emerald-50/60"
                : "border-slate-200 bg-slate-50/70";

          return (
            <div key={stage.id} className={`rounded-lg border p-3 transition-colors ${cardClass}`}>
              <div className="flex items-center justify-between gap-2">
                <span className="text-xs font-semibold text-slate-900">{stage.label}</span>
                {status === "active" && <Loader2 className="h-4 w-4 animate-spin text-blue-600" />}
                {status === "retrying" && <RotateCcw className="h-4 w-4 animate-spin text-amber-600" />}
                {status === "completed" && <CheckCircle2 className="h-4 w-4 text-emerald-600" />}
                {status === "pending" && <Circle className="h-4 w-4 text-slate-300" />}
              </div>
              <p className="mt-1 text-xs text-slate-600">{stage.subtitle}</p>
              {detail && (
                <p className="mt-1.5 text-[11px] font-medium text-slate-800">{detail}</p>
              )}
            </div>
          );
        })}
      </div>

      {streamError && (
        <div className="mt-3 rounded-lg border border-rose-200 bg-rose-50 px-3 py-2 text-xs text-rose-800">
          {streamError}
        </div>
      )}
    </section>
  );
}

