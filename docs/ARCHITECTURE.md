# ResearchPilot — Core System Architecture

ResearchPilot is an **evidence-grounded multi-agent scientific research assistant** designed to answer complex cross-paper questions over academic PDFs with auditable citations, post-draft claim verification, and controlled ablation support (`E1–E5`).

---

## 1. End-to-End Architecture Diagram

```mermaid
flowchart TB
    UI["React + Vite Frontend (frontend/)\nPaperIngestionBar | AgentProgressTracker | VerifiedReportView"]
    API["FastAPI Backend (backend/app/api/main.py)\nGET /api/health | POST /api/papers/ingest | POST /api/research/stream (SSE)"]

    subgraph LG["4-Node LangGraph Workflow (Writer-before-Verifier)"]
        P["1. Planner\ngemini-3.5-flash-lite\nDecomposes query -> subtasks"]
        R["2. Researcher\nHybridRetriever + ArxivClient\nDeduplicates & ranks chunks"]
        W["3. Analyst & Writer\ngemini-3.5-flash-lite\nDrafts table/report + inline citations"]
        V["4. Verifier\ngemini-3.5-flash-lite\nAudits claims into 4 statuses"]
        COND{"Unverified claims\n& iter < 2?"}

        P --> R --> W --> V --> COND
        COND -- "Yes (re-retrieve/revise)" --> R
    end

    OUT["FinalReport (SSE Stream)\nTags remaining unverified claims [Unsupported]"]
    COND -- "No / iter = 2" --> OUT

    subgraph DATA["Data, Parsing & Retrieval Layer"]
        ING["DoclingPDFIngestor\nLayout + Tables + Formulas + OCR fallback\nJSON Cache (data/parsed/)"]
        CHK["SectionAwareChunker\n300-400 tokens (~50 overlap)\nWordPiece-safe for 512-tok Reranker"]
        QD["Qdrant Unified Collection\nDense (BAAI/bge-small-en-v1.5) + Sparse (Qdrant/bm25)\nRRF Fusion -> Cross-Encoder Reranker + Abstention"]
        SQL["SQLite Caches\narxiv_cache.db & s2_cache.db"]
        KG["V3: Neo4j GraphRAG\nCanonicalized Entities + Multi-hop Edges"]
    end

    UI <-->|"HTTP / SSE (/api proxy)"| API
    API --> LG
    API --> ING --> CHK --> QD
    R <--> QD
    R <--> SQL
    R -. "V3 (E5)" .-> KG
```

---

## 2. Architectural Layers & Design Rationale

### A. Discovery & Caching (`arxiv_client.py`, `s2_client.py`)
- **`ArxivClient`** (`backend/app/rag/arxiv_client.py`): Fetches Atom XML metadata and PDFs into `data/papers/` using `httpx`, polite rate-limiting, `tenacity` exponential backoff, and a persistent SQLite cache (`data/cache/arxiv_cache.db`).
- **`SemanticScholarClient`** (`backend/app/rag/s2_client.py`): Fetches paper metadata, citation counts, and reference/citation graphs into `data/cache/s2_cache.db` with `429` retry + circuit-breaker protection, supplying `CITES` edges for V3 GraphRAG.

### B. Structure-Preserving Parsing & Token-Safe Chunking (`ingestion.py`, `chunking.py`)
- **`DoclingPDFIngestor`** (`backend/app/rag/ingestion.py`): Uses **Docling** (`DocumentConverter` with `TableFormerMode.FAST` and `low_memory=True` batching) rather than naive raw text extractors so two-column reading order, Markdown tables, and formula text (`_backfill_formula_text`) remain intact.
  - Runs a per-page and average text-density check (`min_chars_per_page=150`); sparse/scanned PDFs trigger an automatic **OCR fallback** (`do_ocr=True`) and emit density warnings.
  - Persists `ParsedDocument` JSON snapshots under `data/parsed/<paper_id>.json` so re-indexing skips Docling overhead.
- **`SectionAwareChunker`** (`backend/app/rag/chunking.py`): Walks parsed pages sequentially while preserving section heading hierarchy across page breaks.
  - Measures tokens using the Cross-Encoder's WordPiece tokenizer (`cross-encoder/ms-marco-MiniLM-L-6-v2`, with `tiktoken` fallback) to keep every chunk strictly within **`<= 400` tokens** (`300–400` target with `~50`-token overlap and `<40`-token trailing tail merging), preventing silent truncation inside the **512-token** Cross-Encoder input window.
  - Attaches strict Pydantic provenance metadata to every chunk: `paper_id`, `title`, `section`, `page_number`, `chunk_id`, and `arxiv_url`.

### C. Unified Hybrid Retrieval & Confidence Abstention (`retrieval.py`)
- **`HybridRetriever`** (`backend/app/rag/retrieval.py`): Stores both dense vectors (`BAAI/bge-small-en-v1.5`, 384-dim Cosine) and sparse BM25 vectors (`Qdrant/bm25` with IDF modifier) inside the **same Qdrant collection** (embedded `./qdrant_data` by default with zero Docker dependency, or remote `QDRANT_URL`/`QDRANT_API_KEY`).
- Supports three toggleable arms on the exact same index:
  1. `vector_only` (**E1**): Dense cosine similarity baseline.
  2. `hybrid` (**E2**): Dense + BM25 prefetched and merged via **Reciprocal Rank Fusion (RRF)** to capture exact acronyms (`DDIM`, `BLEU`, `MLM`), symbols, and equations.
  3. `hybrid_rerank` (**E3 / E4**): RRF candidates scored by `cross-encoder/ms-marco-MiniLM-L-6-v2` (`max_length=512`), filtering out candidates below `reranker_min_score` so out-of-domain queries abstain cleanly (`[Unsupported]`) instead of feeding noisy context to the LLM.

### D. Writer-Before-Verifier Multi-Agent Orchestration (`backend/app/graph/`)
- **Typed State (`state.py`) & 4-Node `StateGraph` (`workflow.py`)**:
  1. **`Planner`** (`gemini-3.5-flash-lite`): Decomposes complex queries into 2–5 targeted literature subtasks and extracts explicit arXiv IDs.
  2. **`Researcher`**: Runs `HybridRetriever` across subtasks, ingests missing arXiv IDs on demand, and merges deduplicated chunks ranked by score.
  3. **`Analyst & Writer`** (`gemini-3.5-flash-lite`, fixed `thinking_level`): Synthesizes comparative Markdown reports with inline `[chunk_id | Title, p.X]` citations and enumerates atomic `DraftedClaim`s.
  4. **`Verifier`** (`gemini-3.5-flash-lite`): Audits every drafted claim strictly against retrieved chunks into four statuses: `Supported`, `Partially Supported`, `Unsupported`, or `Contradicted`.
- **Loop Safety**: If any key claims are `Unsupported` or `Contradicted` and `iteration_count < 2`, `Verifier` increments `iteration_count` and routes back to `Researcher` with targeted follow-up queries; at `iteration_count == 2` (or when verified), it emits `FinalResearchReport` tagging any remaining unverified claims `[Unsupported]`.
- **PDF Prompt Injection Defense (`prompts.py`)**: All retrieved PDF text is wrapped inside sanitized `<source_chunk id="..." paper="..." page="...">...</source_chunk>` delimiters with explicit system rules treating PDF content strictly as untrusted passive data.

### E. Real-Time Streaming API & UI (`backend/app/api/main.py`, `frontend/`)
- **FastAPI SSE**: `POST /api/research/stream` runs the LangGraph state machine on a worker thread bridged via `asyncio.Queue` to stream `node_transition`, `final_report`, `done`, and `error` SSE frames without HTTP timeouts.
- **React + Vite UI**: Three focused panels (`PaperIngestionBar`, `AgentProgressTracker`, `VerifiedReportView`) render GFM comparison tables, KaTeX equations, live node states, Verification Summary counts, and an expandable Claim Audit & Sources inspector.

---

## 3. Controlled Evaluation & Ablation Architecture (`E1–E5`)

Every ablation arm fixes the final report generator (`gemini-3.5-flash-lite`, fixed thinking level) to isolate the exact contribution of each component with **1,000-resample 95% bootstrap confidence intervals**:

| Arm | Configuration | Variable Isolated | Status |
|---|---|---|---|
| **E1** | `vector_only` + `SingleCallResearchRunner` | Baseline dense RAG | Implemented (`backend/scripts/run_evaluation.py`) |
| **E2** | `hybrid` (Dense + BM25 RRF) + `SingleCallResearchRunner` | Lexical lift on acronyms, model names, equations | Implemented |
| **E3** | `hybrid_rerank` + `SingleCallResearchRunner` | Cross-Encoder `Recall@5` and `MRR` lift | Implemented |
| **E4** | `hybrid_rerank` + 4-Node LangGraph (`Writer → Verifier`) | Multi-agent planning & verification vs. E3 | Implemented |
| **E5** | **E4** + Canonicalized Neo4j GraphRAG | Multi-hop cross-paper graph reasoning & latency cost | Dry-run verified (V3) |

