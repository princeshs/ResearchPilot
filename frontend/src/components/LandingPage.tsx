import { useState, type FormEvent } from "react";
import {
  ArrowRight,
  CheckCircle2,
  Database,
  GitBranch,
  Layers,
  Network,
  RotateCcw,
  ShieldCheck,
  Sparkles,
} from "lucide-react";
import type { HealthResponse } from "../types/api";
import type { ThemeMode } from "../utils/storage";
import { Logo } from "./Logo";
import { ThemeToggle } from "./ThemeToggle";

export const EXAMPLE_QUERIES = [
  "Compare the architecture and training objectives of BERT and T5.",
  "How does scaled dot-product attention work and why is it scaled by sqrt(d_k)?",
  "How do DDPM and DDIM differ in their sampling process and training objective?",
  "Compare classifier guidance and classifier-free guidance in diffusion models.",
];

const GITHUB_REPO_URL = "https://github.com/princeshs/ResearchPilot";

interface LandingPageProps {
  initialQuery: string;
  health: HealthResponse | null;
  healthError: string | null;
  theme: ThemeMode;
  onToggleTheme: () => void;
  onStartWorkspace: (query?: string, autoRun?: boolean) => void;
}

const WORKFLOW_STEPS = [
  {
    id: "01",
    name: "Planner",
    desc: "Decomposes multi-paper research questions into focused retrieval subtasks and detects arXiv IDs.",
  },
  {
    id: "02",
    name: "Researcher",
    desc: "Runs Qdrant dense + BM25 RRF hybrid search, Cross-Encoder reranking, and optional Neo4j GraphRAG.",
  },
  {
    id: "03",
    name: "Analyst & Writer",
    desc: "Synthesizes comparative Markdown tables and LaTeX prose grounded strictly in retrieved <source_chunk> IDs.",
  },
  {
    id: "04",
    name: "Verifier",
    desc: "Audits every claim into Supported, Partially Supported, Unsupported, or Contradicted; loops back on gaps.",
  },
];

export function LandingPage({
  initialQuery,
  health,
  healthError,
  theme,
  onToggleTheme,
  onStartWorkspace,
}: LandingPageProps) {
  const [draftQuery, setDraftQuery] = useState(initialQuery);

  const handleSubmit = (e: FormEvent) => {
    e.preventDefault();
    const cleaned = draftQuery.trim();
    if (cleaned) {
      onStartWorkspace(cleaned, true);
    } else {
      onStartWorkspace(undefined, false);
    }
  };

  return (
    <div className="min-h-screen bg-[var(--rp-bg)] text-[var(--rp-text)]">
      {/* Top Navigation */}
      <header className="border-b border-[var(--rp-border)] bg-[var(--rp-surface)]/90 backdrop-blur-xs">
        <div className="mx-auto flex max-w-6xl items-center justify-between gap-4 px-4 py-3.5 sm:px-6">
          <div className="flex items-center gap-3">
            <Logo size={34} />
            <div>
              <div className="font-display text-base font-bold tracking-tight">ResearchPilot</div>
              <div className="text-[11px] text-[var(--rp-text-secondary)]">
                Evidence-Grounded Scientific Synthesis
              </div>
            </div>
          </div>

          <nav aria-label="Primary navigation" className="flex items-center gap-2 sm:gap-3">
            <a
              href={GITHUB_REPO_URL}
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-1.5 rounded-lg border border-[var(--rp-border)] bg-[var(--rp-surface)] px-3 py-1.5 text-xs font-medium text-[var(--rp-text)] transition-colors hover:border-[#6366F1]/50"
            >
              <GitBranch className="h-3.5 w-3.5 text-[var(--rp-text-secondary)]" />
              GitHub
            </a>
            <ThemeToggle theme={theme} onToggle={onToggleTheme} />
            <button
              type="button"
              onClick={() => onStartWorkspace(undefined, false)}
              className="inline-flex items-center gap-1.5 rounded-lg bg-[#6366F1] px-3.5 py-1.5 text-xs font-semibold text-white transition-colors hover:bg-[#4F46E5]"
            >
              Open Workspace
              <ArrowRight className="h-3.5 w-3.5" />
            </button>
          </nav>
        </div>
      </header>

      <main className="mx-auto max-w-6xl px-4 py-12 sm:px-6 sm:py-16">
        {/* Hero */}
        <section className="mx-auto max-w-4xl">
          <div className="mb-5 flex flex-wrap items-center gap-2 text-xs">
            <span className="inline-flex items-center gap-1.5 rounded-full border border-[var(--rp-border)] bg-[var(--rp-surface)] px-3 py-1 font-mono text-[11px] text-[var(--rp-text-secondary)]">
              LangGraph &middot; Qdrant Hybrid RAG &middot; Neo4j GraphRAG &middot; Gemini
            </span>
            <span
              className={`inline-flex items-center gap-1.5 rounded-full px-2.5 py-1 font-mono text-[11px] ${
                health
                  ? "border border-[#14B8A6]/30 bg-[#14B8A6]/10 text-[#0F766E] dark:text-[#14B8A6]"
                  : "border border-[var(--rp-border)] bg-[var(--rp-surface)] text-[var(--rp-text-secondary)]"
              }`}
              title={healthError ?? undefined}
            >
              <Database className="h-3 w-3" />
              {health
                ? `Backend Connected · ${health.indexed_chunks.toLocaleString()} indexed chunks`
                : "Backend Offline (start FastAPI to execute live queries)"}
            </span>
          </div>

          <h1 className="font-display text-3xl font-bold tracking-tight text-[var(--rp-text)] sm:text-5xl sm:leading-[1.12]">
            Research deeper. Reason across papers. Verify every claim.
          </h1>
          <p className="mt-4 max-w-3xl text-base leading-relaxed text-[var(--rp-text-secondary)] sm:text-lg">
            ResearchPilot parses academic PDFs with layout-aware structure, retrieves evidence across
            dense and lexical indexes, synthesizes cited reports, and audits every claim against its
            source passages before delivering the final answer.
          </p>

          {/* Interactive Query Composer */}
          <form
            onSubmit={handleSubmit}
            className="mt-8 rounded-xl border border-[var(--rp-border)] bg-[var(--rp-surface)] p-3 shadow-xs"
          >
            <label htmlFor="landing-research-query" className="sr-only">
              Enter a scientific research question
            </label>
            <div className="flex flex-col gap-2.5 sm:flex-row sm:items-center">
              <input
                id="landing-research-query"
                type="text"
                value={draftQuery}
                onChange={(e) => setDraftQuery(e.target.value)}
                placeholder="Ask a cross-paper research question (e.g. Compare BERT and T5 training objectives)..."
                className="flex-1 rounded-lg border border-[var(--rp-border)] bg-[var(--rp-bg)] px-3.5 py-2.5 text-sm text-[var(--rp-text)] placeholder:text-[var(--rp-text-secondary)] focus:border-[#6366F1] focus:outline-none"
              />
              <button
                type="submit"
                className="inline-flex items-center justify-center gap-2 rounded-lg bg-[#6366F1] px-5 py-2.5 text-sm font-semibold text-white transition-colors hover:bg-[#4F46E5]"
              >
                <Sparkles className="h-4 w-4" />
                Start Research
              </button>
            </div>

            <div className="mt-3 flex flex-wrap items-center gap-1.5 border-t border-[var(--rp-border)] pt-3">
              <span className="mr-1 font-mono text-[11px] uppercase tracking-wider text-[var(--rp-text-secondary)]">
                Examples
              </span>
              {EXAMPLE_QUERIES.map((example) => (
                <button
                  key={example}
                  type="button"
                  onClick={() => setDraftQuery(example)}
                  className="rounded-md border border-[var(--rp-border)] bg-[var(--rp-bg)] px-2.5 py-1 text-left text-xs text-[var(--rp-text-secondary)] transition-colors hover:border-[#6366F1]/50 hover:text-[var(--rp-text)]"
                >
                  {example}
                </button>
              ))}
            </div>
          </form>
        </section>

        {/* Core Architecture Pillars */}
        <section aria-labelledby="pillars-heading" className="mt-16">
          <div className="mb-6 flex items-baseline justify-between">
            <h2 id="pillars-heading" className="font-display text-xl font-semibold tracking-tight">
              Grounded Synthesis Architecture
            </h2>
            <span className="font-mono text-xs text-[var(--rp-text-secondary)]">
              Docling &rarr; Qdrant &rarr; LangGraph &rarr; Neo4j
            </span>
          </div>

          <div className="grid gap-4 md:grid-cols-3">
            <div className="rounded-xl border border-[var(--rp-border)] bg-[var(--rp-surface)] p-5">
              <div className="mb-3 inline-flex h-9 w-9 items-center justify-center rounded-lg bg-[#6366F1]/10 text-[#6366F1]">
                <Layers className="h-4 w-4" />
              </div>
              <h3 className="font-display text-base font-semibold">Hybrid RAG + Reranking</h3>
              <p className="mt-2 text-sm leading-relaxed text-[var(--rp-text-secondary)]">
                Combines <code className="text-xs">BAAI/bge-small-en-v1.5</code> dense embeddings
                and <code className="text-xs">Qdrant/bm25</code> sparse search via Reciprocal Rank
                Fusion, followed by Cross-Encoder reranking and threshold abstention.
              </p>
            </div>

            <div className="rounded-xl border border-[var(--rp-border)] bg-[var(--rp-surface)] p-5">
              <div className="mb-3 inline-flex h-9 w-9 items-center justify-center rounded-lg bg-[#14B8A6]/12 text-[#0D9488] dark:text-[#14B8A6]">
                <Network className="h-4 w-4" />
              </div>
              <h3 className="font-display text-base font-semibold">Optional Neo4j GraphRAG</h3>
              <p className="mt-2 text-sm leading-relaxed text-[var(--rp-text-secondary)]">
                Links canonicalized models, datasets, metrics, and paper citations in Neo4j to
                surface additional chunk candidates for cross-paper synthesis when enabled in the
                backend.
              </p>
            </div>

            <div className="rounded-xl border border-[var(--rp-border)] bg-[var(--rp-surface)] p-5">
              <div className="mb-3 inline-flex h-9 w-9 items-center justify-center rounded-lg bg-[#6366F1]/10 text-[#6366F1]">
                <ShieldCheck className="h-4 w-4" />
              </div>
              <h3 className="font-display text-base font-semibold">Post-Draft Claim Auditing</h3>
              <p className="mt-2 text-sm leading-relaxed text-[var(--rp-text-secondary)]">
                Enforces Writer-before-Verifier execution. Every claim is audited strictly against
                retrieved chunks as Supported, Partially Supported, Unsupported, or Contradicted.
              </p>
            </div>
          </div>
        </section>

        {/* Workflow Schematic */}
        <section
          aria-labelledby="workflow-heading"
          className="mt-14 rounded-xl border border-[var(--rp-border)] bg-[var(--rp-surface)] p-6"
        >
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--rp-border)] pb-4">
            <div>
              <h2 id="workflow-heading" className="font-display text-lg font-semibold">
                4-Node LangGraph Verification Loop
              </h2>
              <p className="text-xs text-[var(--rp-text-secondary)]">
                Real-time state transitions streamed over SSE with up to 2 targeted re-retrieval
                retries when unsupported or contradicted claims are flagged.
              </p>
            </div>
            <span className="inline-flex items-center gap-1.5 rounded-full border border-[var(--rp-border)] bg-[var(--rp-bg)] px-2.5 py-1 font-mono text-[11px] text-[var(--rp-text-secondary)]">
              <RotateCcw className="h-3 w-3 text-[#6366F1]" />
              Bounded retry loop (max 2)
            </span>
          </div>

          <div className="mt-5 grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
            {WORKFLOW_STEPS.map((step) => (
              <div
                key={step.id}
                className="relative rounded-lg border border-[var(--rp-border)] bg-[var(--rp-bg)] p-4"
              >
                <div className="flex items-center justify-between">
                  <span className="font-mono text-xs font-semibold text-[#6366F1]">
                    STEP {step.id}
                  </span>
                  <CheckCircle2 className="h-3.5 w-3.5 text-[#14B8A6]" />
                </div>
                <div className="mt-1.5 font-display text-sm font-semibold">{step.name}</div>
                <p className="mt-1 text-xs leading-relaxed text-[var(--rp-text-secondary)]">
                  {step.desc}
                </p>
              </div>
            ))}
          </div>

          <div className="mt-4 flex flex-wrap items-center justify-between gap-3 rounded-lg border border-dashed border-[var(--rp-border)] bg-[var(--rp-bg)] px-4 py-2.5 text-xs text-[var(--rp-text-secondary)]">
            <span>
              <strong className="font-medium text-[var(--rp-text)]">Verification loop:</strong> If
              the Verifier flags unsupported or contradicted claims with remaining iteration budget,
              execution loops back from <span className="font-mono">Verifier &rarr; Researcher</span>{" "}
              with targeted follow-up queries before emitting the Final Report.
            </span>
            <button
              type="button"
              onClick={() => onStartWorkspace(undefined, false)}
              className="inline-flex items-center gap-1 font-semibold text-[#6366F1] hover:underline"
            >
              Launch Workspace
              <ArrowRight className="h-3.5 w-3.5" />
            </button>
          </div>
        </section>
      </main>
    </div>
  );
}

