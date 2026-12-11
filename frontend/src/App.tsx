import { useCallback, useEffect, useRef, useState } from "react";
import { fetchHealth, streamResearch } from "./api/client";
import { EXAMPLE_QUERIES, LandingPage } from "./components/LandingPage";
import { ResearchWorkspace } from "./components/ResearchWorkspace";
import type {
  FinalResearchReport,
  HealthResponse,
  IngestResponse,
  KnownPaperRecord,
  NodeName,
  NodeTransitionEvent,
  ResearchSession,
  RetrievalSelection,
} from "./types/api";
import {
  loadKnownPapers,
  loadSessions,
  loadStoredTheme,
  mergeCitedPapers,
  mergeIngestedPapers,
  saveKnownPapers,
  saveSessions,
  saveStoredTheme,
  type ThemeMode,
} from "./utils/storage";

const MAX_ITERATIONS = 2;

export function App() {
  const [view, setView] = useState<"landing" | "workspace">("landing");
  const [theme, setTheme] = useState<ThemeMode>(() => loadStoredTheme());

  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);

  const [query, setQuery] = useState(EXAMPLE_QUERIES[0]);
  const [retrievalSelection, setRetrievalSelection] =
    useState<RetrievalSelection>("hybrid_rerank");

  const effectiveSelection: RetrievalSelection =
    retrievalSelection === "graph_rag" && !health?.graph_configured
      ? "hybrid_rerank"
      : retrievalSelection;

  const [sessions, setSessions] = useState<ResearchSession[]>(() => loadSessions());
  const [activeSessionId, setActiveSessionId] = useState<string | null>(null);
  const [knownPapers, setKnownPapers] = useState<KnownPaperRecord[]>(() => loadKnownPapers());

  const [isStreaming, setIsStreaming] = useState(false);
  const [activeNode, setActiveNode] = useState<NodeName | null>(null);
  const [failedNode, setFailedNode] = useState<NodeName | null>(null);
  const [completedNodes, setCompletedNodes] = useState<Set<NodeName>>(new Set());
  const [iterationCount, setIterationCount] = useState(0);
  const [elapsedMs, setElapsedMs] = useState<number | null>(null);
  const [lastEvents, setLastEvents] = useState<Partial<Record<NodeName, NodeTransitionEvent>>>({});
  const [nodeHistory, setNodeHistory] = useState<NodeTransitionEvent[]>([]);
  const [streamError, setStreamError] = useState<string | null>(null);
  const [finalReport, setFinalReport] = useState<FinalResearchReport | null>(null);

  const abortRef = useRef<AbortController | null>(null);
  const streamStartRef = useRef<number | null>(null);

  useEffect(() => {
    const root = document.documentElement;
    if (theme === "dark") {
      root.classList.add("dark");
    } else {
      root.classList.remove("dark");
    }
    saveStoredTheme(theme);
  }, [theme]);

  useEffect(() => {
    if (!isStreaming) {
      return;
    }
    const timer = window.setInterval(() => {
      if (streamStartRef.current !== null) {
        setElapsedMs(Date.now() - streamStartRef.current);
      }
    }, 200);
    return () => window.clearInterval(timer);
  }, [isStreaming]);

  const toggleTheme = useCallback(() => {
    setTheme((prev) => (prev === "dark" ? "light" : "dark"));
  }, []);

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
    (response: IngestResponse) => {
      void refreshHealth();
      setKnownPapers((prev) => {
        const next = mergeIngestedPapers(prev, response.papers);
        saveKnownPapers(next);
        return next;
      });
    },
    [refreshHealth],
  );

  const handleCancelStream = useCallback(() => {
    abortRef.current?.abort();
    abortRef.current = null;
    if (streamStartRef.current !== null) {
      setElapsedMs(Date.now() - streamStartRef.current);
    }
    setIsStreaming(false);
    setActiveNode(null);
  }, []);

  const executeQuery = useCallback(
    async (explicitQuery?: string) => {
      const targetQuery = (explicitQuery ?? query).trim();
      if (!targetQuery) return;

      abortRef.current?.abort();
      const controller = new AbortController();
      abortRef.current = controller;

      const startTs = Date.now();
      streamStartRef.current = startTs;

      setIsStreaming(true);
      setActiveSessionId(null);
      setStreamError(null);
      setFinalReport(null);
      setLastEvents({});
      setNodeHistory([]);
      setCompletedNodes(new Set());
      setIterationCount(0);
      setElapsedMs(0);
      setFailedNode(null);
      setActiveNode("planner");

      const nextActiveMap: Record<NodeName, NodeName | null> = {
        planner: "researcher",
        researcher: "writer",
        writer: "verifier",
        verifier: null,
      };

      let localEvents: Partial<Record<NodeName, NodeTransitionEvent>> = {};
      let localHistory: NodeTransitionEvent[] = [];
      let localReport: FinalResearchReport | null = null;
      let currentNodeTracker: NodeName | null = "planner";

      try {
        await streamResearch(
          {
            query: targetQuery,
            retrieval_mode:
              effectiveSelection === "graph_rag" ? "hybrid_rerank" : effectiveSelection,
            use_graph: effectiveSelection === "graph_rag",
            top_k_per_query: 5,
            max_iterations: MAX_ITERATIONS,
          },
          {
            onNodeTransition: (event) => {
              localEvents = { ...localEvents, [event.node]: event };
              localHistory = [...localHistory, event];
              setLastEvents(localEvents);
              setNodeHistory(localHistory);
              if (typeof event.iteration === "number") {
                setIterationCount(event.iteration);
              }

              setCompletedNodes((prev) => {
                const next = new Set(prev);
                next.add(event.node);
                if (event.node === "verifier" && event.should_retry) {
                  next.delete("researcher");
                  next.delete("writer");
                  next.delete("verifier");
                }
                return next;
              });

              if (event.node === "verifier" && event.should_retry) {
                currentNodeTracker = "researcher";
                setActiveNode("researcher");
              } else {
                currentNodeTracker = nextActiveMap[event.node];
                setActiveNode(currentNodeTracker);
              }
            },
            onFinalReport: (report) => {
              localReport = report;
              setFinalReport(report);
              setIterationCount(report.iterations_executed);
              setKnownPapers((prev) => {
                const next = mergeCitedPapers(prev, report);
                saveKnownPapers(next);
                return next;
              });
            },
            onDone: () => {
              const totalMs = Date.now() - startTs;
              setElapsedMs(totalMs);
              setIsStreaming(false);
              setActiveNode(null);

              if (localReport) {
                const sessionId =
                  typeof crypto !== "undefined" && typeof crypto.randomUUID === "function"
                    ? crypto.randomUUID()
                    : `sess-${startTs}`;
                const record: ResearchSession = {
                  id: sessionId,
                  query: targetQuery,
                  retrievalSelection: effectiveSelection,
                  createdAt: new Date(startTs).toISOString(),
                  elapsedMs: totalMs,
                  report: localReport,
                  nodeEvents: localEvents,
                  nodeHistory: localHistory,
                  errorMessage: null,
                };
                setSessions((prev) => {
                  const next = [record, ...prev.filter((s) => s.id !== sessionId)].slice(0, 25);
                  saveSessions(next);
                  return next;
                });
                setActiveSessionId(sessionId);
              }
            },
            onError: (message) => {
              setElapsedMs(Date.now() - startTs);
              setFailedNode(currentNodeTracker);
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
        setElapsedMs(Date.now() - startTs);
        setFailedNode(currentNodeTracker);
        setStreamError(err instanceof Error ? err.message : String(err));
        setIsStreaming(false);
        setActiveNode(null);
      }
    },
    [query, effectiveSelection],
  );

  const handleStartWorkspace = useCallback(
    (initialQuery?: string, autoRun = false) => {
      if (initialQuery) {
        setQuery(initialQuery);
      }
      setView("workspace");
      if (autoRun && initialQuery) {
        void executeQuery(initialQuery);
      }
    },
    [executeQuery],
  );

  const handleNewResearch = useCallback(() => {
    abortRef.current?.abort();
    setIsStreaming(false);
    setActiveNode(null);
    setFailedNode(null);
    setActiveSessionId(null);
    setFinalReport(null);
    setLastEvents({});
    setNodeHistory([]);
    setCompletedNodes(new Set());
    setIterationCount(0);
    setElapsedMs(null);
    setStreamError(null);
    setQuery("");
  }, []);

  const handleSelectSession = useCallback((session: ResearchSession) => {
    abortRef.current?.abort();
    setIsStreaming(false);
    setActiveNode(null);
    setFailedNode(null);
    setActiveSessionId(session.id);
    setQuery(session.query);
    setRetrievalSelection(session.retrievalSelection);
    setFinalReport(session.report);
    setLastEvents(session.nodeEvents);
    setNodeHistory(session.nodeHistory);
    setCompletedNodes(new Set(Object.keys(session.nodeEvents) as NodeName[]));
    setIterationCount(session.report?.iterations_executed ?? 0);
    setElapsedMs(session.elapsedMs);
    setStreamError(session.errorMessage);
  }, []);

  const handleDeleteSession = useCallback(
    (sessionId: string) => {
      setSessions((prev) => {
        const next = prev.filter((s) => s.id !== sessionId);
        saveSessions(next);
        return next;
      });
      if (activeSessionId === sessionId) {
        setActiveSessionId(null);
      }
    },
    [activeSessionId],
  );

  if (view === "landing") {
    return (
      <LandingPage
        initialQuery={query}
        health={health}
        healthError={healthError}
        theme={theme}
        onToggleTheme={toggleTheme}
        onStartWorkspace={handleStartWorkspace}
      />
    );
  }

  return (
    <ResearchWorkspace
      health={health}
      healthError={healthError}
      onRefreshHealth={refreshHealth}
      onIngested={handleIngested}
      query={query}
      onQueryChange={setQuery}
      retrievalSelection={effectiveSelection}
      onRetrievalSelectionChange={setRetrievalSelection}
      isStreaming={isStreaming}
      onSubmitQuery={() => void executeQuery()}
      onCancelStream={handleCancelStream}
      activeNode={activeNode}
      failedNode={failedNode}
      completedNodes={completedNodes}
      iterationCount={iterationCount}
      maxIterations={MAX_ITERATIONS}
      elapsedMs={elapsedMs}
      lastEvents={lastEvents}
      nodeHistory={nodeHistory}
      streamError={streamError}
      report={finalReport}
      sessions={sessions}
      activeSessionId={activeSessionId}
      onSelectSession={handleSelectSession}
      onDeleteSession={handleDeleteSession}
      onNewResearch={handleNewResearch}
      knownPapers={knownPapers}
      theme={theme}
      onToggleTheme={toggleTheme}
      onGoHome={() => setView("landing")}
    />
  );
}

export default App;
