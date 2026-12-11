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
    R --> W["3. Analyst & Writer\n(gemini-3.5-flash-lite)"]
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
   - Uses Google's `google-genai` SDK (`GEMINI_API_KEY` from `.env`): `gemini-3.5-flash-lite` for `Planner` and `Verifier`, and `gemini-3.5-flash-lite` (fixed thinking level) for `Analyst & Writer` and the single-call E1–E3 baseline (`backend/app/rag/single_call.py`).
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
    │   │       ├── writer.py          # Comparative report + claims (gemini-3.5-flash-lite)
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
For production deployment (Vercel frontend + hosted FastAPI backend) and environment variable setup, see [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md).

### 5. Reproduce the evaluation

The reviewed snapshot includes 30 held-out questions, 100 verifier pairs, 10 development questions, and five official QASPER v0.3 questions. The main live index contains 61 public arXiv papers and 5,495 chunks. The separate QASPER index contains two papers and 85 chunks. Verify the tracked evaluation inputs before running either benchmark.

```bash
FROZEN=experiments/results/frozen_inputs
export QDRANT_URL=
export RERANKER_MIN_SCORE=-4
(cd "$FROZEN" && sha256sum -c SHA256SUMS)
```

To restore the exact local evaluation indexes and graph metadata, copy `qdrant_data/researchpilot-evaluation.tar.gz` from the release workspace and extract it into a fresh checkout. The archive is stored locally under the Git-ignored `qdrant_data/` directory. Compare its hash before extraction.

```bash
sha256sum -c experiments/results/release_demo/evaluation-archive.sha256
tar -xzf qdrant_data/researchpilot-evaluation.tar.gz
```

If the archive is unavailable, run the following commands in Bash to rebuild the indexes from the public paper IDs. Supply the paper IDs explicitly and keep the regenerated manifests separate from the frozen snapshot. Verify counts and reviewed chunk IDs before scoring. Use the archived index for exact reproduction if arXiv revisions or parser versions yield different passages.

```bash
mapfile -t PAPER_IDS < <(python -c 'import json,sys; print(*(p["paper_id"] for p in json.load(open(sys.argv[1]))["papers"]), sep="\n")' "$FROZEN/corpus_manifest.json")
backend/.venv/bin/python backend/scripts/build_eval_corpus.py \
  --paper-ids "${PAPER_IDS[@]}" --fail-fast \
  --qdrant-path qdrant_data/public_arxiv_eval \
  --manifest-path qdrant_data/public_arxiv_eval/rebuilt_manifest.json
backend/.venv/bin/python backend/scripts/build_eval_corpus.py \
  --paper-ids 1911.10742 1904.09131 --fail-fast \
  --qdrant-path qdrant_data/qasper-v03-sample/index \
  --manifest-path qdrant_data/qasper-v03-sample/rebuilt_manifest.json
```

Run a small offline benchmark to exercise retrieval, metrics and checkpointing. The offline runner uses stub answers and heuristic scoring.

```bash
backend/.venv/bin/python backend/scripts/run_evaluation.py \
  --test-file "$FROZEN/test_questions.json" --verifier-file "$FROZEN/verifier_pairs.json" \
  --qdrant-path qdrant_data/public_arxiv_eval --arms E1 E2 E3 E4 \
  --include-qasper --qasper-file "$FROZEN/qasper.json" \
  --qasper-qdrant-path qdrant_data/qasper-v03-sample/index \
  --dry-run --limit 2 --output-dir experiments/results/reproduction_smoke
```

The full live command, Neo4j build command, acceptance checks and scorecard are in the [roadmap](docs/ROADMAP.md). Resume interruptions with the same inputs, configuration, and output directory. The checkpoint stores completed question records and verifier predictions. The curated scientific graph covers a subset of the corpus, and the verifier set repeats some claim templates across passages.

### Controlled benchmark results

The live Flash-Lite run covered 30 held-out questions per arm, 20 QASPER question–arm results, and 100 verifier predictions on the frozen public evaluation data.

| Target | Observed | Result |
|---|---|---|
| E3 Recall@5 lift over E1 ≥ 10 pp | −4.44 pp | Missed |
| E4 faithfulness ≥ 0.85 and ≥ 5 pp lift in faithfulness and citation precision over E3 | Faithfulness 0.995. Lifts +0.80 pp and −0.50 pp. | Absolute faithfulness passed. Both lift targets were missed. |
| E5 Recall@5 lift over E4 ≥ 5 pp and median latency < 90 s | −0.56 pp and 18.62 s | Latency passed. Recall lift was missed. |
| Verifier Macro-F1 ≥ 0.80 | 0.922 with 95% CI [0.863, 0.962] | Passed |

[Final submission report](docs/FINAL_REPORT.md) · [Live benchmark report](experiments/results/controlled_flash_lite/e1_e5_benchmark.md) · [Per-question results](experiments/results/controlled_flash_lite/e1_e5_benchmark.json) · [Full scorecard with intervals](docs/ROADMAP.md#final-scorecard)

### 6. Demo and report exports

Configure `NEO4J_URI`, `NEO4J_USER`, `NEO4J_PASSWORD`, and `NEO4J_DATABASE` to enable GraphRAG. Build the dedicated evaluation graph using the frozen manifest and facts. Start the API with `QDRANT_PATH=qdrant_data/public_arxiv_eval` after the benchmark releases its embedded index lock.

In the browser, ask **Compare the architecture and training objectives of BERT and T5.** Open a citation in **Claim Audit & Sources** and check the linked PDF page. Select **Markdown** and **Print / Save PDF** on the completed report. Compare the exported claim statuses, chunk IDs and source pages against the browser report.

The final-revision clean-copy demo produced these checked artifacts. [Markdown report](experiments/results/release_demo/final_revision/researchpilot-report.md) · [PDF report](experiments/results/release_demo/final_revision/researchpilot-report.pdf) · [Citation record](experiments/results/release_demo/final_revision/citation-check.json)
