"""FastAPI backend with SSE streaming for ResearchPilot V2."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from backend.app.config import get_settings
from backend.app.graph.workflow import build_research_graph, stream_research
from backend.app.llm import (
    GeminiClient,
    GeminiQuotaExceededError,
    MissingGeminiAPIKeyError,
)
from backend.app.rag.arxiv_client import ArxivClient
from backend.app.rag.chunking import SectionAwareChunker
from backend.app.rag.ingestion import DoclingPDFIngestor
from backend.app.rag.retrieval import HybridRetriever
from backend.app.rag.scientific_graph import ScientificGraph
from backend.app.schemas import PaperMetadata, RetrievalMode

logger = logging.getLogger(__name__)


class ResearchStreamRequest(BaseModel):
    """Payload for `POST /api/research/stream`."""

    query: str = Field(..., min_length=3)
    retrieval_mode: RetrievalMode = Field(default=RetrievalMode.HYBRID_RERANK)
    top_k_per_query: int = Field(default=5, ge=1, le=20)
    max_iterations: int = Field(default=2, ge=1, le=5)
    use_graph: bool = False


class IngestPaperSummary(BaseModel):
    """Summary of one ingested and indexed paper."""

    paper_id: str
    title: str
    total_pages: int
    chunks_indexed: int
    used_ocr: bool
    low_text_density: bool


class IngestResponse(BaseModel):
    """Response for `POST /api/papers/ingest`."""

    papers: list[IngestPaperSummary]
    total_chunks_indexed: int
    collection_chunk_count: int


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Initialize shared singletons (Qdrant retriever, Docling, chunker, Gemini) cleanly."""
    settings = get_settings()
    retriever = HybridRetriever()
    retriever.ensure_collection(recreate=False)

    app.state.settings = settings
    app.state.retriever = retriever
    app.state.arxiv_client = ArxivClient()
    app.state.ingestor = DoclingPDFIngestor()
    app.state.chunker = SectionAwareChunker()
    app.state.llm_client = GeminiClient()
    app.state.graph = build_research_graph(
        retriever=retriever,
        llm_client=app.state.llm_client,
        arxiv_client=app.state.arxiv_client,
        ingestor=app.state.ingestor,
        chunker=app.state.chunker,
        allow_arxiv_ingestion=settings.allow_arxiv_ingestion,
    )
    app.state.scientific_graph = None
    app.state.graph_rag = None
    try:
        if settings.neo4j_uri and settings.neo4j_password:
            app.state.scientific_graph = ScientificGraph(
                settings.neo4j_uri, settings.neo4j_user, settings.neo4j_password, settings.neo4j_database,
            )
            app.state.graph_rag = build_research_graph(
                retriever=retriever, llm_client=app.state.llm_client,
                arxiv_client=app.state.arxiv_client, ingestor=app.state.ingestor, chunker=app.state.chunker,
                allow_arxiv_ingestion=settings.allow_arxiv_ingestion,
                graph_candidates=app.state.scientific_graph.candidate_chunk_ids,
            )
        yield
    finally:
        if app.state.scientific_graph is not None:
            app.state.scientific_graph.driver.close()
        retriever.close()


app = FastAPI(
    title="ResearchPilot API",
    version="0.2.0",
    description="Evidence-grounded multi-agent scientific research assistant (V2).",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _format_sse(event: str, data: dict[str, Any]) -> str:
    payload = json.dumps(data, ensure_ascii=False, default=str)
    return f"event: {event}\ndata: {payload}\n\n"


def _summarize_node_update(node_name: str, update: dict[str, Any]) -> dict[str, Any]:
    """Build a compact JSON-serializable payload describing a LangGraph node transition."""
    summary: dict[str, Any] = {
        "node": node_name,
        "iteration": int(update.get("iteration_count", 0)) if "iteration_count" in update else None,
        "node_trace": update.get("node_trace", []),
    }
    if node_name == "planner":
        subtasks = update.get("subtasks", [])
        summary["subtasks"] = [s.model_dump() for s in subtasks]
        summary["arxiv_ids_to_fetch"] = update.get("arxiv_ids_to_fetch", [])
    elif node_name == "researcher":
        results = update.get("retrieved_results", [])
        summary["retrieved_count"] = len(results)
        summary["top_chunks"] = [
            {
                "chunk_id": r.chunk.chunk_id,
                "paper_id": r.chunk.paper_id,
                "title": r.chunk.title,
                "section": r.chunk.section,
                "page_number": r.chunk.page_number,
                "score": round(r.score, 4),
            }
            for r in results[:5]
        ]
    elif node_name == "writer":
        claims = update.get("drafted_claims", [])
        summary["draft_chars"] = len(update.get("draft_report", ""))
        summary["claims_count"] = len(claims)
    elif node_name == "verifier":
        ver_summary = update.get("verification_summary")
        summary["verification_summary"] = ver_summary.model_dump() if ver_summary else None
        summary["should_retry"] = bool(update.get("should_retry", False))
        summary["pending_followup_queries"] = update.get("pending_queries", [])
    return summary


@app.get("/api/health")
async def health_check(request: Request) -> dict[str, Any]:
    """Return service health, Qdrant index stats, and configured model identifiers."""
    settings = request.app.state.settings
    retriever: HybridRetriever = request.app.state.retriever
    llm_client: GeminiClient = request.app.state.llm_client

    return {
        "status": "ok",
        "collection": retriever.collection_name,
        "indexed_chunks": retriever.count_chunks(),
        "gemini_configured": llm_client.is_configured,
        "graph_configured": request.app.state.graph_rag is not None,
        "models": {
            "planner_verifier": settings.planner_verifier_model,
            "writer": settings.writer_model,
            "writer_thinking_level": settings.writer_thinking_level,
            "dense_embeddings": settings.dense_model_name,
            "sparse_embeddings": settings.sparse_model_name,
            "reranker": settings.reranker_model_name,
        },
    }


@app.post("/api/research/stream")
async def research_stream(body: ResearchStreamRequest, request: Request) -> StreamingResponse:
    """Run the 4-node LangGraph workflow and stream node transitions + final report via SSE."""
    llm_client: GeminiClient = request.app.state.llm_client
    if not llm_client.is_configured:
        raise HTTPException(
            status_code=503,
            detail=(
                "GEMINI_API_KEY is not configured. Set GEMINI_API_KEY in `.env` "
                "before invoking `/api/research/stream`."
            ),
        )

    graph = request.app.state.graph
    if body.use_graph:
        if body.retrieval_mode != RetrievalMode.HYBRID_RERANK:
            raise HTTPException(status_code=422, detail="GraphRAG requires hybrid reranking.")
        graph = request.app.state.graph_rag
        if graph is None:
            raise HTTPException(status_code=503, detail="Configure Neo4j to enable GraphRAG.")
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[tuple[str, dict[str, Any]] | None] = asyncio.Queue()

    def _worker() -> None:
        try:
            for node_name, update in stream_research(
                graph=graph,
                query=body.query,
                retrieval_mode=body.retrieval_mode,
                top_k_per_query=body.top_k_per_query,
                max_iterations=body.max_iterations,
            ):
                loop.call_soon_threadsafe(
                    queue.put_nowait,
                    ("node_transition", _summarize_node_update(node_name, update)),
                )
                if node_name == "verifier" and update.get("final_report") is not None:
                    final_report = update["final_report"]
                    loop.call_soon_threadsafe(
                        queue.put_nowait,
                        ("final_report", final_report.model_dump()),
                    )
            loop.call_soon_threadsafe(queue.put_nowait, ("done", {"status": "completed"}))
        except MissingGeminiAPIKeyError as exc:
            loop.call_soon_threadsafe(
                queue.put_nowait,
                ("error", {"code": "missing_api_key", "detail": str(exc)}),
            )
        except GeminiQuotaExceededError as exc:
            loop.call_soon_threadsafe(
                queue.put_nowait,
                ("error", {"code": "quota_exceeded", "detail": str(exc)}),
            )
        except Exception as exc:
            logger.exception("Error during LangGraph research stream")
            loop.call_soon_threadsafe(
                queue.put_nowait,
                ("error", {"code": "workflow_error", "detail": str(exc)}),
            )
        finally:
            loop.call_soon_threadsafe(queue.put_nowait, None)

    threading.Thread(target=_worker, daemon=True).start()

    async def event_generator() -> AsyncIterator[str]:
        while True:
            item = await queue.get()
            if item is None:
                break
            event_name, payload = item
            yield _format_sse(event_name, payload)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


def _parse_arxiv_ids_value(raw_value: Any) -> list[str]:
    if isinstance(raw_value, list):
        items = [str(v).strip() for v in raw_value if str(v).strip()]
    elif isinstance(raw_value, str):
        text = raw_value.strip()
        if not text:
            return []
        if text.startswith("["):
            parsed = json.loads(text)
            items = [str(v).strip() for v in parsed if str(v).strip()]
        else:
            items = [part.strip() for part in text.split(",") if part.strip()]
    else:
        items = []
    return list(dict.fromkeys(items))


def _sanitize_upload_stem(filename: str) -> str:
    stem = Path(filename).stem
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", stem).strip("._")
    return cleaned or "uploaded_paper"


@app.post("/api/papers/ingest", response_model=IngestResponse)
async def ingest_papers(request: Request) -> IngestResponse:
    """Ingest papers into Docling -> Chunking -> Qdrant from JSON `arxiv_ids` or multipart PDFs."""
    settings = request.app.state.settings
    arxiv_client: ArxivClient = request.app.state.arxiv_client
    ingestor: DoclingPDFIngestor = request.app.state.ingestor
    chunker: SectionAwareChunker = request.app.state.chunker
    retriever: HybridRetriever = request.app.state.retriever

    content_type = request.headers.get("content-type", "").lower()
    arxiv_ids: list[str] = []
    force_reparse = False
    uploaded_pdfs: dict[str, PaperMetadata] = {}

    if "application/json" in content_type:
        try:
            body = await request.json()
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="Send a valid JSON request body.") from exc
        if not isinstance(body, dict):
            raise HTTPException(status_code=400, detail="Send arXiv IDs in a JSON object.")
        arxiv_ids = _parse_arxiv_ids_value(body.get("arxiv_ids", []))
        force_reparse = bool(body.get("force_reparse", False))
    elif "multipart/form-data" in content_type:
        form = await request.form()
        for val in form.getlist("arxiv_ids"):
            arxiv_ids.extend(_parse_arxiv_ids_value(val))
        arxiv_ids = list(dict.fromkeys(arxiv_ids))
        force_reparse = str(form.get("force_reparse", "false")).lower() == "true"

        settings.papers_dir.mkdir(parents=True, exist_ok=True)
        file_items = [*form.getlist("files"), *form.getlist("file")]
        for upload in file_items:
            if not hasattr(upload, "read"):
                continue
            raw_bytes = await upload.read()
            if not raw_bytes.startswith(b"%PDF-"):
                raise HTTPException(
                    status_code=400,
                    detail=f"Uploaded file '{getattr(upload, 'filename', 'unknown')}' is not a valid PDF.",
                )
            stem = _sanitize_upload_stem(upload.filename or "uploaded.pdf")
            paper_id = f"upload-{hashlib.sha256(raw_bytes).hexdigest()}"
            dest_path = settings.papers_dir / f"{paper_id}.pdf"
            if not dest_path.exists():
                with TemporaryDirectory(dir=settings.papers_dir) as staging:
                    staged = Path(staging) / dest_path.name
                    staged.write_bytes(raw_bytes)
                    staged.replace(dest_path)
            uploaded_pdfs[paper_id] = PaperMetadata(
                paper_id=paper_id,
                title=stem.replace("_", " "),
                arxiv_url=f"local://papers/{paper_id}.pdf",
                pdf_url=f"local://papers/{paper_id}.pdf",
                pdf_path=str(dest_path),
            )
    else:
        raise HTTPException(
            status_code=415,
            detail="Send `application/json` with `arxiv_ids` or `multipart/form-data` with PDF `files`.",
        )

    if not arxiv_ids and not uploaded_pdfs:
        raise HTTPException(
            status_code=400,
            detail="Provide at least one `arxiv_ids` entry or uploaded PDF file.",
        )

    def _run_ingestion() -> IngestResponse:
        papers_to_process: list[PaperMetadata] = []
        if arxiv_ids:
            papers_to_process.extend(arxiv_client.fetch_papers(arxiv_ids, download_pdfs=True))
        papers_to_process.extend(uploaded_pdfs.values())

        summaries: list[IngestPaperSummary] = []
        total_indexed = 0
        for paper in papers_to_process:
            if not paper.pdf_path:
                continue
            parsed = ingestor.parse_pdf(paper.pdf_path, paper=paper, force_reparse=force_reparse)
            chunks = chunker.chunk_document(parsed, paper=paper)
            retriever.delete_paper_chunks(paper.paper_id)
            indexed = retriever.index_chunks(chunks)
            total_indexed += indexed
            summaries.append(
                IngestPaperSummary(
                    paper_id=paper.paper_id,
                    title=paper.title,
                    total_pages=parsed.total_pages,
                    chunks_indexed=indexed,
                    used_ocr=parsed.used_ocr,
                    low_text_density=parsed.low_text_density,
                )
            )

        return IngestResponse(
            papers=summaries,
            total_chunks_indexed=total_indexed,
            collection_chunk_count=retriever.count_chunks(),
        )

    return await asyncio.to_thread(_run_ingestion)

