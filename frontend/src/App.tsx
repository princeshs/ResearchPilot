import { useCallback, useEffect, useRef, useState } from "react";
import { fetchHealth, streamResearch } from "./api/client";
import { AgentProgressTracker } from "./components/AgentProgressTracker";
import { PaperIngestionBar } from "./components/PaperIngestionBar";
import { VerifiedReportView } from "./components/VerifiedReportView";
import type {
  FinalResearchReport,
  HealthResponse,
  IngestResponse,
  NodeName,
  NodeTransitionEvent,
  RetrievalMode,
} from "./types/api";

const MAX_ITERATIONS = 2;

export function App() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);

  const [query, setQuery] = useState(
    "Compare the architecture and training objectives of BERT and T5.",
  );
  const [retrievalMode, setRetrievalMode] = useState<RetrievalMode | "graph_rag">("hybrid_rerank");
  const activeMode = retrievalMode === "graph_rag" && !health?.graph_configured
    ? "hybrid_rerank"
    : retrievalMode;

  const [isStreaming, setIsStreaming] = useState(false);
  const [activeNode, setActiveNode] = useState<NodeName | null>(null);
  const [completedNodes, setCompletedNodes] = useState<Set<NodeName>>(new Set());
  const [iterationCount, setIterationCount] = useState(0);
  const [lastEvents, setLastEvents] = useState<Partial<Record<NodeName, NodeTransitionEvent>>>({});
  const [streamError, setStreamError] = useState<string | null>(null);
  const [finalReport, setFinalReport] = useState<FinalResearchReport | null>(null);

  const abortRef = useRef<AbortController | null>(null);

  const refreshHealth = useCallback(async () => {
    try {
      const data = await fetchHealth();
      setHealth(data);
      setHealthError(null);
    } catch (err) {
      setHealth(null);
      setHealthError(err instanceof Error ? err.message : String(err));
    }
  }, []);

  useEffect(() => {
    void refreshHealth();
    return () => {
      abortRef.current?.abort();
    };
  }, [refreshHealth]);

  const handleIngested = useCallback(
    (_response: IngestResponse) => {
      void refreshHealth();
    },
    [refreshHealth],
  );

  const handleCancelStream = useCallback(() => {
    abortRef.current?.abort();
    abortRef.current = null;
    setIsStreaming(false);
    setActiveNode(null);
  }, []);

  const handleSubmitQuery = useCallback(async () => {
    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;

    setIsStreaming(true);
    setStreamError(null);
    setFinalReport(null);
    setLastEvents({});
    setCompletedNodes(new Set());
    setIterationCount(0);
    setActiveNode("planner");

    const nextActiveMap: Record<NodeName, NodeName | null> = {
      planner: "researcher",
      researcher: "writer",
      writer: "verifier",
      verifier: null,
    };

    try {
      await streamResearch(
        {
          query: query.trim(),
          retrieval_mode: activeMode === "graph_rag" ? "hybrid_rerank" : activeMode,
          use_graph: activeMode === "graph_rag",
          top_k_per_query: 5,
          max_iterations: MAX_ITERATIONS,
        },
        {
          onNodeTransition: (event) => {
            setLastEvents((prev) => ({ ...prev, [event.node]: event }));
            if (typeof event.iteration === "number") {
              setIterationCount(event.iteration);
            }

            setCompletedNodes((prev) => {
              const next = new Set(prev);
              next.add(event.node);
              // When Verifier triggers another loop, mark Researcher..Verifier pending again.
              if (event.node === "verifier" && event.should_retry) {
                next.delete("researcher");
                next.delete("writer");
                next.delete("verifier");
              }
              return next;
            });

            if (event.node === "verifier" && event.should_retry) {
              setActiveNode("researcher");
            } else {
              setActiveNode(nextActiveMap[event.node]);
            }
          },
          onFinalReport: (report) => {
            setFinalReport(report);
            setIterationCount(report.iterations_executed);
          },
          onDone: () => {
            setIsStreaming(false);
            setActiveNode(null);
          },
          onError: (message) => {
            setStreamError(message);
            setIsStreaming(false);
            setActiveNode(null);
          },
        },
        controller.signal,
      );
    } catch (err) {
      if (err instanceof DOMException && err.name === "AbortError") {
        return;
      }
      setStreamError(err instanceof Error ? err.message : String(err));
      setIsStreaming(false);
      setActiveNode(null);
    }
  }, [query, activeMode]);

  return (
    <div className="min-h-screen bg-slate-50">
      <header className="research-controls border-b border-slate-200 bg-white">
        <div className="mx-auto flex max-w-5xl items-center justify-between px-4 py-3">
          <div>
            <h1 className="text-lg font-bold tracking-tight text-slate-900">ResearchPilot</h1>
            <p className="text-xs text-slate-500">
              Evidence-Grounded Multi-Agent Scientific Research Assistant
            </p>
          </div>
          {health && (
            <div className="hidden text-right text-[11px] text-slate-500 sm:block">
              <div>Planner/Verifier: {health.models.planner_verifier}</div>
              <div>Writer: {health.models.writer}</div>
            </div>
          )}
        </div>
      </header>

      <main className="mx-auto max-w-5xl space-y-5 px-4 py-6">
        <div className="research-controls space-y-5">
          <PaperIngestionBar
            health={health}
            healthError={healthError}
            onRefreshHealth={refreshHealth}
            onIngested={handleIngested}
          />

          <AgentProgressTracker
            query={query}
            onQueryChange={setQuery}
            retrievalMode={activeMode}
            graphConfigured={health?.graph_configured ?? false}
            onRetrievalModeChange={setRetrievalMode}
            isStreaming={isStreaming}
            onSubmitQuery={() => void handleSubmitQuery()}
            onCancelStream={handleCancelStream}
            activeNode={activeNode}
            completedNodes={completedNodes}
            iterationCount={iterationCount}
            maxIterations={MAX_ITERATIONS}
            lastEvents={lastEvents}
            streamError={streamError}
          />

        </div>
        <VerifiedReportView report={finalReport} isStreaming={isStreaming} />
      </main>
    </div>
  );
}

export default App;

