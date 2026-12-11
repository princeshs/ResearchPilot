# ResearchPilot Production Deployment Guide

ResearchPilot runs as a **static React + Vite SPA (`frontend/`)** paired with a **separately hosted FastAPI + ML backend (`backend/`)**, plus **Qdrant** and optional **Neo4j**.

> Never set `GEMINI_API_KEY`, `S2_API_KEY`, `QDRANT_API_KEY`, or `NEO4J_PASSWORD` in Vercel or any `VITE_*` variable. Only `VITE_API_BASE_URL` belongs in the browser bundle.

---

## 1. Frontend Deployment on Vercel (`frontend/`)

1. Import the repository into Vercel and set:
   - **Root Directory:** `frontend`
   - **Framework Preset:** `Vite`
   - **Install Command:** `npm ci`
   - **Build Command:** `npm run build` (`tsc -b && vite build`)
   - **Output Directory:** `dist`
2. Configure **Environment Variables** in Vercel:
   - `VITE_API_BASE_URL` = `https://<your-backend-host>` (for example, `https://researchpilot-api.onrender.com`, without trailing slash).
3. SPA routing & headers are defined in `frontend/vercel.json`.

### Vercel CLI Deployment
```bash
cd frontend
npm ci
npm run build
npx vercel --prod
```

---

## 2. Backend Hosting Requirements (`backend/`)

The FastAPI backend cannot run inside Vercel serverless functions because Docling, CPU PyTorch, `fastembed`, `sentence-transformers`, and long-lived SSE streams require a persistent container or VM host (Render, Railway, Fly.io, AWS EC2, or GCP Cloud Run).

### Required Runtime & Environment
- **Memory:** Minimum **2–4 GB RAM** (to hold Docling + CPU PyTorch + `BAAI/bge-small-en-v1.5` + `Qdrant/bm25` + `cross-encoder/ms-marco-MiniLM-L-6-v2`).
- **System dependencies:** `poppler-utils` (needed for OCR fallback on scanned PDFs).
- **Python dependencies (CPU PyTorch):**
  ```bash
  uv venv backend/.venv
  backend/.venv/bin/python -m pip install --upgrade pip
  uv pip install --python backend/.venv/bin/python --torch-backend cpu -r backend/requirements.txt
  ```
- **Start command:**
  ```bash
  backend/.venv/bin/uvicorn backend.app.api.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1
  ```
  > Keep `--workers 1` if using embedded local `QDRANT_PATH=./qdrant_data`, because local Qdrant locks its directory to a single OS process. Multiple workers require remote `QDRANT_URL`.

### Backend Environment Variables
Set these strictly on your backend host (`.env` / host secrets manager):
- `GEMINI_API_KEY` (required for synthesis/verification; Tier-1 billing recommended for public traffic)
- `PLANNER_VERIFIER_MODEL=gemini-3.5-flash-lite`
- `WRITER_MODEL=gemini-3.5-flash-lite`
- `WRITER_THINKING_LEVEL=MEDIUM`
- `RERANKER_MIN_SCORE=-4.0`
- `QDRANT_URL` + `QDRANT_API_KEY` (recommended Qdrant Cloud) OR persistent disk mounted at `QDRANT_PATH`, `PAPERS_DIR`, `PARSED_DIR`, `CACHE_DB_PATH`, `S2_CACHE_DB_PATH`
- Optional GraphRAG: `NEO4J_URI`, `NEO4J_USER`, `NEO4J_PASSWORD`, `NEO4J_DATABASE`
- Optional Semantic Scholar key: `S2_API_KEY`

---

## 3. Recommended Backend Hardening Before Public Launch

The current backend (`backend/app/api/main.py`) is built for local/single-user evaluation. Before exposing a paid `GEMINI_API_KEY` publicly, implement the following in the backend:

1. **Restrict CORS:** Update `CORSMiddleware(allow_origins=...)` in `backend/app/api/main.py` from `["*"]` to your exact Vercel origin (e.g. `https://researchpilot.vercel.app`).
2. **Long-running SSE Timeouts & Reverse Proxy Buffering:**
   - The backend emits `X-Accel-Buffering: no` and `Cache-Control: no-cache` on `POST /api/research/stream`.
   - Ensure your host/proxy (Nginx/Cloudflare/Render/Railway) sets proxy read/idle timeouts $\ge 180\text{s}$ and disables response buffering.
   - Using direct `VITE_API_BASE_URL` calls from the browser to the backend avoids Vercel serverless proxy timeout caps on SSE streams.
3. **Abuse Prevention & Rate Limiting:**
   - Add per-IP rate limiting (e.g., `slowapi`) or API/demo token authentication on `POST /api/research/stream` and `POST /api/papers/ingest`.
   - Enforce a multipart upload size cap (`POST /api/papers/ingest` reads full uploaded PDFs into memory) and consider `ALLOW_ARXIV_INGESTION=false` for read-only public demos.

---

## 4. Future Backend API Requirements (Documented Without Modifying Pipeline)

The current API exposes `/api/health`, `/api/papers/ingest`, and `/api/research/stream`. To unlock the remaining interactive workspace features without client-side mocks:

1. **Interactive Knowledge Graph (`GET /api/graph/subgraph`):**
   - Return `{ nodes: [{ id, label, properties }], edges: [{ source, target, type, chunk_id, quote }] }` from `ScientificGraph` (`backend/app/rag/scientific_graph.py`) scoped to either the corpus or cited `paper_id`s.
2. **Global Paper Catalog (`GET /api/papers`):**
   - Scroll/list distinct indexed papers (`paper_id`, `title`, `chunk_count`, `arxiv_url`) from Qdrant so the sidebar can display the full backend corpus before a user runs queries.
3. **Chunk Excerpt Lookup (`GET /api/chunks/{chunk_id}`):**
   - Return full chunk `text` for a cited `chunk_id` so the Evidence Panel can render full passage quotes alongside page links.

