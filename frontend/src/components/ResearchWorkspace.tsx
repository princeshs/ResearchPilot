import { useEffect, useState } from "react";
import { PanelLeftClose, PanelLeftOpen, PanelRightClose, PanelRightOpen } from "lucide-react";
import type {
  FinalResearchReport,
  HealthResponse,
  IngestResponse,
  KnownPaperRecord,
  NodeChunkPreview,
  NodeName,
  NodeTransitionEvent,
  ResearchSession,
  RetrievalSelection,
} from "../types/api";
import type { ThemeMode } from "../utils/storage";
import { CenterResearchPanel } from "./CenterResearchPanel";
import { LeftSidebar } from "./LeftSidebar";
import { Logo } from "./Logo";
import { RightEvidencePanel, type EvidenceTab } from "./RightEvidencePanel";
import { ThemeToggle } from "./ThemeToggle";

interface ResearchWorkspaceProps {
  health: HealthResponse | null;
  healthError: string | null;
  onRefreshHealth: () => Promise<void>;
  onIngested: (response: IngestResponse) => void;
  query: string;
  onQueryChange: (value: string) => void;
  retrievalSelection: RetrievalSelection;
  onRetrievalSelectionChange: (mode: RetrievalSelection) => void;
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
  sessions: ResearchSession[];
  activeSessionId: string | null;
  onSelectSession: (session: ResearchSession) => void;
  onDeleteSession: (sessionId: string) => void;
  onNewResearch: () => void;
  knownPapers: KnownPaperRecord[];
  theme: ThemeMode;
  onToggleTheme: () => void;
  onGoHome: () => void;
}

export function ResearchWorkspace({
  health,
  healthError,
  onRefreshHealth,
  onIngested,
  query,
  onQueryChange,
  retrievalSelection,
  onRetrievalSelectionChange,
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
  sessions,
  activeSessionId,
  onSelectSession,
  onDeleteSession,
  onNewResearch,
  knownPapers,
  theme,
  onToggleTheme,
  onGoHome,
}: ResearchWorkspaceProps) {
  const [leftOpen, setLeftOpen] = useState(true);
  const [rightOpen, setRightOpen] = useState(true);
  const [mobileLeftOpen, setMobileLeftOpen] = useState(false);
  const [mobileRightOpen, setMobileRightOpen] = useState(false);
  const [evidenceTab, setEvidenceTab] = useState<EvidenceTab>("claims");
  const [selectedChunkId, setSelectedChunkId] = useState<string | null>(null);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        setMobileLeftOpen(false);
        setMobileRightOpen(false);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, []);

  const topChunksPreview: NodeChunkPreview[] = lastEvents.researcher?.top_chunks ?? [];

  const handleSelectCitation = (chunkId: string) => {
    setSelectedChunkId(chunkId);
    setEvidenceTab("sources");
    setRightOpen(true);
    if (window.innerWidth < 1024) {
      setMobileRightOpen(true);
    }
    window.setTimeout(() => {
      const el = document.getElementById(`source-card-${chunkId}`);
      el?.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }, 60);
  };

  return (
    <div className="flex min-h-screen flex-col bg-[var(--rp-bg)] text-[var(--rp-text)]">
      {/* Workspace Header */}
      <header className="no-print sticky top-0 z-30 border-b border-[var(--rp-border)] bg-[var(--rp-surface)]/95 backdrop-blur-xs">
        <div className="flex h-14 items-center justify-between gap-3 px-3 sm:px-4">
          <div className="flex items-center gap-2">
            {/* Mobile Left Drawer Toggle */}
            <button
              type="button"
              onClick={() => setMobileLeftOpen(true)}
              aria-label="Open library and ingestion drawer"
              aria-expanded={mobileLeftOpen}
              className="rounded-lg border border-[var(--rp-border)] p-1.5 text-[var(--rp-text-secondary)] hover:text-[var(--rp-text)] lg:hidden"
            >
              <PanelLeftOpen className="h-4 w-4" />
            </button>

            {/* Desktop Left Collapse Toggle */}
            <button
              type="button"
              onClick={() => setLeftOpen((prev) => !prev)}
              aria-label={leftOpen ? "Collapse left sidebar" : "Expand left sidebar"}
              aria-expanded={leftOpen}
              title={leftOpen ? "Collapse left sidebar" : "Expand left sidebar"}
              className="hidden rounded-lg border border-[var(--rp-border)] p-1.5 text-[var(--rp-text-secondary)] hover:text-[var(--rp-text)] lg:inline-flex"
            >
              {leftOpen ? (
                <PanelLeftClose className="h-4 w-4" />
              ) : (
                <PanelLeftOpen className="h-4 w-4" />
              )}
            </button>

            <button
              type="button"
              onClick={onGoHome}
              className="flex items-center gap-2.5 rounded-lg px-1 py-0.5 text-left hover:opacity-90"
            >
              <Logo size={28} />
              <div>
                <div className="font-display text-sm font-bold tracking-tight">ResearchPilot</div>
                <div className="hidden text-[10px] text-[var(--rp-text-secondary)] sm:block">
                  Evidence-Grounded Workspace
                </div>
              </div>
            </button>
          </div>

          <div className="flex items-center gap-2">
            {health && (
              <div className="hidden items-center gap-2 rounded-lg border border-[var(--rp-border)] bg-[var(--rp-bg)] px-2.5 py-1 font-mono text-[10px] text-[var(--rp-text-secondary)] md:flex">
                <span>Writer: {health.models.writer}</span>
                <span>&middot;</span>
                <span>Verifier: {health.models.planner_verifier}</span>
              </div>
            )}

            <ThemeToggle theme={theme} onToggle={onToggleTheme} />

            {/* Mobile Right Drawer Toggle */}
            <button
              type="button"
              onClick={() => setMobileRightOpen(true)}
              aria-label="Open evidence and verification drawer"
              aria-expanded={mobileRightOpen}
              className="rounded-lg border border-[var(--rp-border)] p-1.5 text-[var(--rp-text-secondary)] hover:text-[var(--rp-text)] lg:hidden"
            >
              <PanelRightOpen className="h-4 w-4" />
            </button>

            {/* Desktop Right Collapse Toggle */}
            <button
              type="button"
              onClick={() => setRightOpen((prev) => !prev)}
              aria-label={rightOpen ? "Collapse evidence panel" : "Expand evidence panel"}
              aria-expanded={rightOpen}
              title={rightOpen ? "Collapse evidence panel" : "Expand evidence panel"}
              className="hidden rounded-lg border border-[var(--rp-border)] p-1.5 text-[var(--rp-text-secondary)] hover:text-[var(--rp-text)] lg:inline-flex"
            >
              {rightOpen ? (
                <PanelRightClose className="h-4 w-4" />
              ) : (
                <PanelRightOpen className="h-4 w-4" />
              )}
            </button>
          </div>
        </div>
      </header>

      {/* Responsive Three-Panel Body */}
      <div className="flex flex-1 lg:h-[calc(100vh-3.5rem)] lg:overflow-hidden">
        {/* Desktop Left Sidebar */}
        {leftOpen && (
          <aside
            aria-label="Papers and session history"
            className="no-print hidden w-80 shrink-0 border-r border-[var(--rp-border)] lg:block lg:overflow-hidden"
          >
            <LeftSidebar
              health={health}
              healthError={healthError}
              onRefreshHealth={onRefreshHealth}
              onIngested={onIngested}
              sessions={sessions}
              activeSessionId={activeSessionId}
              onSelectSession={onSelectSession}
              onDeleteSession={onDeleteSession}
              onNewResearch={onNewResearch}
              knownPapers={knownPapers}
            />
          </aside>
        )}

        {/* Center Research Panel */}
        <main className="min-w-0 flex-1 overflow-y-auto px-4 py-5 sm:px-6 lg:px-8">
          <CenterResearchPanel
            query={query}
            onQueryChange={onQueryChange}
            retrievalSelection={retrievalSelection}
            onRetrievalSelectionChange={onRetrievalSelectionChange}
            graphConfigured={health?.graph_configured ?? false}
            isStreaming={isStreaming}
            onSubmitQuery={onSubmitQuery}
            onCancelStream={onCancelStream}
            activeNode={activeNode}
            failedNode={failedNode}
            completedNodes={completedNodes}
            iterationCount={iterationCount}
            maxIterations={maxIterations}
            elapsedMs={elapsedMs}
            lastEvents={lastEvents}
            nodeHistory={nodeHistory}
            streamError={streamError}
            report={report}
            onSelectCitation={handleSelectCitation}
          />
        </main>

        {/* Desktop Right Evidence Panel */}
        {rightOpen && (
          <aside
            aria-label="Evidence and claim audits"
            className="no-print hidden w-96 shrink-0 border-l border-[var(--rp-border)] lg:block lg:overflow-hidden"
          >
            <RightEvidencePanel
              report={report}
              health={health}
              retrievalSelection={retrievalSelection}
              activeTab={evidenceTab}
              onTabChange={setEvidenceTab}
              selectedChunkId={selectedChunkId}
              onSelectChunkId={setSelectedChunkId}
              topChunksPreview={topChunksPreview}
            />
          </aside>
        )}
      </div>

      {/* Mobile Left Drawer */}
      {mobileLeftOpen && (
        <div
          role="dialog"
          aria-modal="true"
          aria-label="Navigation and paper ingestion"
          className="no-print fixed inset-0 z-50 flex lg:hidden"
        >
          <div
            className="fixed inset-0 bg-black/50"
            onClick={() => setMobileLeftOpen(false)}
          />
          <div className="relative z-10 h-full w-80 max-w-[85vw] border-r border-[var(--rp-border)] bg-[var(--rp-surface)] shadow-xl">
            <LeftSidebar
              health={health}
              healthError={healthError}
              onRefreshHealth={onRefreshHealth}
              onIngested={onIngested}
              sessions={sessions}
              activeSessionId={activeSessionId}
              onSelectSession={onSelectSession}
              onDeleteSession={onDeleteSession}
              onNewResearch={onNewResearch}
              knownPapers={knownPapers}
              onCloseMobile={() => setMobileLeftOpen(false)}
            />
          </div>
        </div>
      )}

      {/* Mobile Right Drawer */}
      {mobileRightOpen && (
        <div
          role="dialog"
          aria-modal="true"
          aria-label="Evidence and claim verification"
          className="no-print fixed inset-0 z-50 flex justify-end lg:hidden"
        >
          <div
            className="fixed inset-0 bg-black/50"
            onClick={() => setMobileRightOpen(false)}
          />
          <div className="relative z-10 h-full w-96 max-w-[90vw] border-l border-[var(--rp-border)] bg-[var(--rp-surface)] shadow-xl">
            <RightEvidencePanel
              report={report}
              health={health}
              retrievalSelection={retrievalSelection}
              activeTab={evidenceTab}
              onTabChange={setEvidenceTab}
              selectedChunkId={selectedChunkId}
              onSelectChunkId={setSelectedChunkId}
              topChunksPreview={topChunksPreview}
              onCloseMobile={() => setMobileRightOpen(false)}
            />
          </div>
        </div>
      )}
    </div>
  );
}

