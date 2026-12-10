# ResearchPilot

**An Evidence-Grounded Multi-Agent Scientific Research Assistant Using Hybrid RAG and Knowledge Graphs**

> Ingestion, audited reports, Neo4j GraphRAG, and Markdown/PDF export are implemented. The E1–E5 dry run is available, and the controlled benchmark awaits human-reviewed labels. [Roadmap and verification record](docs/ROADMAP.md)

---

## Core Architecture

> Full deep-dive design rationale and component contracts: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)

```mermaid
flowchart LR
    U["React + Vite UI"] -->|"REST / SSE"| API["FastAPI Backend"]
    API --> P["1. Planner\n(gemini-3.5-flash-lite)"]
    P --> R["2. Researcher\n(Qdrant Hybrid + arXiv)"]
    R --> W["3. Analyst & Writer\n(gemini-4-hydrogen)"]
    W --> V["4. Verifier\n(gemini-3.5-flash-lite)"]
    V -->|"Unsupported & iter < 2"| R
    V -->|"Verified / iter = 2"| OUT["Final Report (SSE)\nFlags [Unsupported]"]
    R <--> DATA["Docling (300-400 tok) | Qdrant Dense+BM25+Rerank | SQLite Caches"]
```

### Architecture Layers Overview

### V1 — Scientific PDF Ingestion & Hybrid Retrieval
1. **arXiv Discovery & Caching (`backend/app/rag/arxiv_client.py`)**
   - Fetches Atom API metadata via `httpx` with `tenacity` exponential backoff, caches metadata in SQLite (`data/cache/arxiv_cache.db`), and downloads PDFs idempotently into `data/papers/`.
2. **Structure-Preserving PDF Ingestion (`backend/app/rag/ingestion.py`)**
   - Uses **Docling** (`DocumentConverter`) to preserve reading order, tables, formula glyphs, and page provenance, caching each `ParsedDocument` as JSON under `data/parsed/<paper_id>.json`.
   - Includes per-page text-density checks with automatic OCR fallback (`do_ocr=True`).
3. **Section-Aware Token-Safe Chunking (`backend/app/rag/chunking.py`)**
   - Splits Markdown by headings across page breaks into **300–400 token chunks** (~50-token overlap, merging trailing `<40`-token section tails when `<= 400`) measured with the Cross-Encoder's WordPiece tokenizer (`tiktoken` fallback).
   - Attaches strict Pydantic metadata: `paper_id`, `title`, `section`, `page_number`, `chunk_id`, `arxiv_url`.
4. **Unified Qdrant Hybrid Search + Reranking (`backend/app/rag/retrieval.py`)**
   - Stores dense (`BAAI/bge-small-en-v1.5`) and sparse BM25 (`Qdrant/bm25` with IDF) vectors in one Qdrant collection (`./qdrant_data` by default, or `QDRANT_URL`/`QDRANT_API_KEY`).
   - Supports toggleable `vector_only` (E1), `hybrid` via RRF (E2), and `hybrid_rerank` using `cross-encoder/ms-marco-MiniLM-L-6-v2` (E3).

### V2 — Multi-Agent LangGraph Workflow & FastAPI SSE
1. **Gemini SDK Integration (`backend/app/llm.py`)**
   - Uses Google's `google-genai` SDK (`GEMINI_API_KEY` from `.env`): `gemini-3.5-flash-lite` for `Planner` and `Verifier`, and `gemini-4-hydrogen` (fixed thinking level) for `Analyst & Writer` and the single-call E1–E3 baseline (`backend/app/rag/single_call.py`).
2. **Writer-Before-Verifier LangGraph (`backend/app/graph/`)**
   - `Planner` -> `Researcher` (`HybridRetriever` + `ArxivClient`) -> `Analyst & Writer` (inline `[chunk_id | Title, p.X]` citations) -> `Verifier` (4-status claim audit: `Supported`, `Partially Supported`, `Unsupported`, `Contradicted`).
   - Bounded retry loop: if key claims are `Unsupported` or `Contradicted` and `iteration_count < 2`, loops back to `Researcher` with targeted follow-up queries; otherwise emits the final report with unverified claims tagged `[Unsupported]`.
   - Security: retrieved PDF passages are wrapped in `<source_chunk ...>...</source_chunk>` XML delimiters and explicitly marked as untrusted passive data (`backend/app/rag/prompts.py`).
3. **FastAPI SSE Backend (`backend/app/api/main.py`)**
   - `GET /api/health` — index stats, Gemini configuration status, and active model stack.
   - `POST /api/papers/ingest` — ingests arXiv IDs (`application/json`) or uploaded PDFs (`multipart/form-data`) into Docling -> Chunking -> Qdrant.
   - `POST /api/research/stream` — streams Server-Sent Events (`node_transition`, `final_report`, `done`, `error`).
4. **React + Vite Frontend (`frontend/`)**
   - **Paper Ingestion Bar** (`frontend/src/components/PaperIngestionBar.tsx`): arXiv IDs & PDF upload calling `POST /api/papers/ingest`, plus live indexed chunk count from `GET /api/health`.
   - **Live Agent Progress Tracker** (`frontend/src/components/AgentProgressTracker.tsx`): streams `POST /api/research/stream` via `fetch` SSE, updating `Planner -> Researcher -> Analyst & Writer -> Verifier` and `iteration_count` in real time.
   - **Verified Report & Citation Audit View** (`frontend/src/components/VerifiedReportView.tsx`): renders GFM tables & KaTeX equations (`react-markdown`, `remark-gfm`, `remark-math`, `rehype-katex`), Verification Summary counts, and an expandable Claim Audit & Sources list.
   - Vite proxies `/api` -> `http://127.0.0.1:8000` (`frontend/vite.config.ts`).

---

## Project Layout

```text
ResearchPilot/
├── .env.example
├── README.md
├── docs/
│   └── ARCHITECTURE.md                # System diagram, design rationale & E1-E5 table
├── frontend/
│   ├── package.json
│   ├── vite.config.ts                 # /api proxy -> http://127.0.0.1:8000
│   └── src/
│       ├── api/client.ts              # REST & fetch SSE stream parser
│       ├── types/api.ts               # TypeScript contracts matching FastAPI schemas
│       ├── components/
│       │   ├── PaperIngestionBar.tsx
│       │   ├── AgentProgressTracker.tsx
│       │   └── VerifiedReportView.tsx
│       └── App.tsx
└── backend/
    ├── requirements.txt
    ├── app/
    │   ├── config.py                  # Pydantic Settings (.env, paths, models)
    │   ├── llm.py                     # google-genai SDK wrapper + retry + thinking config
    │   ├── schemas.py                 # V1/V2 Pydantic models
    │   ├── api/
    │   │   └── main.py                # FastAPI server + SSE streaming
    │   ├── graph/
    │   │   ├── state.py               # TypedDict ResearchState
    │   │   ├── workflow.py            # Compiled 4-node StateGraph + bounded routing
    │   │   └── nodes/
    │   │       ├── planner.py         # Subtask decomposition (gemini-3.5-flash-lite)
    │   │       ├── researcher.py      # Qdrant Hybrid RAG + on-demand arXiv fetch
    │   │       ├── writer.py          # Comparative report + claims (gemini-4-hydrogen)
    │   │       └── verifier.py        # 4-status claim audit (gemini-3.5-flash-lite)
    │   ├── evaluation/
    │   │   ├── schemas.py             # Eval questions, verifier pairs, CI & report schemas
    │   │   └── metrics.py             # Recall@5, MRR, LLM judge, 95% bootstrap CIs, Macro-F1
    │   └── rag/
    │       ├── arxiv_client.py        # arXiv Atom API client + SQLite cache + backoff
    │       ├── s2_client.py           # Semantic Scholar Graph API client + SQLite cache
    │       ├── ingestion.py           # Docling PDF parser + JSON cache + OCR fallback
    │       ├── chunking.py            # Section-aware 300-400 token chunker
    │       ├── prompts.py             # <source_chunk> XML wrapper & security guard
    │       ├── retrieval.py           # Qdrant dense+BM25 RRF + Cross-Encoder abstention
    │       └── single_call.py         # Single-call E1-E3 baseline generator
    └── scripts/
        ├── test_v1_retrieval.py       # V1 ingestion + retrieval verification
        ├── test_v2_graph.py           # V2 Part A, retry cap, LangGraph & SSE verification
        ├── build_eval_corpus.py       # 55-paper curated corpus loader + manifest
        ├── prepare_eval_datasets.py   # Dev/Test/QASPER/Verifier templates & candidate helper
        └── run_evaluation.py          # Controlled E1-E4 + QASPER + Verifier Macro-F1 runner
```

---

## Quickstart

### 1. Create Virtual Environment & Install Dependencies
```bash
uv venv backend/.venv
source backend/.venv/bin/activate
uv pip install --torch-backend cpu -r backend/requirements.txt
```

### 2. Configure `.env`
```bash
cp .env.example .env
# Add GEMINI_API_KEY=<your_google_ai_studio_key>
```

### 3. Run V1 & V2 Verifications

The V1 smoke test uses Poppler's `pdftoppm` and `pdftotext` to generate a scanned PDF fixture and check indexed citations against their source pages.

```bash
# V1: Parse and index five papers through arXiv and PDF uploads in a temporary collection
backend/.venv/bin/python backend/scripts/test_v1_retrieval.py

# Seed the default collection for the V2 verification
backend/.venv/bin/python backend/scripts/build_eval_corpus.py --limit 3 --skip-existing --fail-fast

# V2: Verify parsed cache, chunk merge, retry cap, /api/health, LangGraph & SSE
backend/.venv/bin/python backend/scripts/test_v2_graph.py --verify-sse
```

### 4. Start Backend & Frontend (2-Command Startup)
Terminal 1 — FastAPI backend:
```bash
backend/.venv/bin/uvicorn backend.app.api.main:app --reload --port 8000
```

Terminal 2 — React + Vite frontend (proxying `/api` to port `8000`):
```bash
cd frontend && npm install && npm run dev
```
Open `http://127.0.0.1:5173` in your browser. To verify the frontend production build:
```bash
cd frontend && npm run build
```

### 5. Run the evaluation

The [corpus manifest](data/eval/corpus_manifest.json) records 63 papers and 5,643 chunks. This checkout has a repaired local index under `qdrant_data/task1_eval.CBkOiv`. For a new index, supply the intended corpus papers to `build_eval_corpus.py`. Its default set contains the original 55 curated arXiv papers. Eight custom inputs complete the recorded manifest, including two local PDF entries.

```bash
EVAL_INDEX=qdrant_data/task1_eval.CBkOiv
backend/.venv/bin/python backend/scripts/prepare_eval_datasets.py \
  --qdrant-path "$EVAL_INDEX" --populate-candidates

backend/.venv/bin/python backend/scripts/run_evaluation.py \
  --qdrant-path "$EVAL_INDEX" --dry-run --limit 2 \
  --output-dir experiments/results/dry_run
```

The [saved pilot](experiments/results/roadmap_pilot/benchmark_dry_run.md) checks E1–E5 execution using stub answers and provisional labels. For live results, have a human review the evidence IDs and verifier pairs. Keep the development questions for tuning. Select the approved corpus for live model calls and use the same fixed writer and evidence budget across arms. The runner saves completed questions and verifier predictions to SQLite. Repeat the same command and output directory to resume a stopped run.

The four repository-written single-paper examples are local smoke questions. For official QASPER results, import held-out examples with `backend/scripts/import_qasper.py`, map the source evidence to reviewed chunks in a dedicated index, then provide both `--qasper-file` and `--qasper-qdrant-path`. The [roadmap](docs/ROADMAP.md) records the five imported examples.

### 6. Enable GraphRAG

Set `NEO4J_URI`, `NEO4J_USER`, `NEO4J_PASSWORD`, and `NEO4J_DATABASE` for a Neo4j database dedicated to the evaluation corpus. The checked-in scientific facts cover a subset of the corpus and retain exact chunk IDs and source quotes. Use `--extract-to` to generate further candidates for review.

```bash
backend/.venv/bin/python backend/scripts/build_scientific_graph.py \
  --qdrant-path "$EVAL_INDEX" --facts data/eval/graph_facts.json

backend/.venv/bin/python backend/scripts/run_evaluation.py \
  --qdrant-path "$EVAL_INDEX" --arms E1 E2 E3 E4 E5 \
  --include-qasper --qasper-file data/eval/qasper_v03_candidates.json \
  --qasper-qdrant-path qdrant_data/qasper-v03-sample/index \
  --dry-run --limit 2 --output-dir experiments/results/roadmap_pilot
```

Restart the API with the Neo4j settings to select **GraphRAG** in the UI. Select **Markdown** or **Print / Save PDF** on a completed report to export the synthesis, claim statuses, and sources. ArXiv citation links open the PDF at the cited page.
