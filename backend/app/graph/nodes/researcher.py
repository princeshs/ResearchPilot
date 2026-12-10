"""Node 2: Researcher — retrieves evidence from Qdrant Hybrid RAG and cached arXiv."""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence

from backend.app.graph.state import ResearchState
from backend.app.rag.arxiv_client import ArxivClient
from backend.app.rag.chunking import SectionAwareChunker
from backend.app.rag.ingestion import DoclingPDFIngestor
from backend.app.rag.retrieval import HybridRetriever
from backend.app.schemas import RetrievalMode, RetrievalResult

logger = logging.getLogger(__name__)


def make_researcher_node(
    retriever: HybridRetriever,
    arxiv_client: ArxivClient | None = None,
    ingestor: DoclingPDFIngestor | None = None,
    chunker: SectionAwareChunker | None = None,
    max_context_chunks: int = 24,
    graph_candidates: Callable[[str, Sequence[str]], list[str]] | None = None,
) -> Callable[[ResearchState], dict]:
    """Create the LangGraph Researcher node backed by `HybridRetriever` and `ArxivClient`."""

    def researcher_node(state: ResearchState) -> dict:
        pending_queries = state.get("pending_queries") or [state["query"]]
        retrieval_mode = RetrievalMode(state.get("retrieval_mode", RetrievalMode.HYBRID_RERANK.value))
        top_k = int(state.get("top_k_per_query", 5))
        arxiv_ids_to_fetch = list(state.get("arxiv_ids_to_fetch", []))

        # Ingest any explicitly requested arXiv papers not yet present in Qdrant.
        if arxiv_ids_to_fetch and arxiv_client is not None:
            missing_ids = [pid for pid in arxiv_ids_to_fetch if not retriever.has_paper(pid)]
            if missing_ids:
                logger.info("[Researcher] Ingesting missing arXiv papers on demand: %s", missing_ids)
                active_ingestor = ingestor or DoclingPDFIngestor()
                active_chunker = chunker or SectionAwareChunker()
                papers = arxiv_client.fetch_papers(missing_ids, download_pdfs=True)
                for paper in papers:
                    if paper.pdf_path:
                        parsed = active_ingestor.parse_pdf(paper.pdf_path, paper=paper)
                        chunks = active_chunker.chunk_document(parsed, paper=paper)
                        retriever.index_chunks(chunks)

        # Merge new retrieval hits into existing accumulated results (deduplicated by chunk_id).
        merged_by_chunk: dict[str, RetrievalResult] = {
            res.chunk.chunk_id: res for res in state.get("retrieved_results", [])
        }

        if retriever.count_chunks() > 0:
            for subquery in pending_queries:
                logger.info(
                    "[Researcher] Searching (%s, top_k=%d): %s",
                    retrieval_mode.value,
                    top_k,
                    subquery,
                )
                hits = retriever.search(
                    query=subquery,
                    top_k=top_k,
                    mode=retrieval_mode,
                    candidate_k=max(25, top_k * 4),
                    paper_ids=state.get("paper_scope") or None,
                    graph_candidates=graph_candidates,
                )
                for hit in hits:
                    existing = merged_by_chunk.get(hit.chunk.chunk_id)
                    if existing is None or hit.score > existing.score:
                        merged_by_chunk[hit.chunk.chunk_id] = hit
        else:
            logger.warning("[Researcher] Qdrant collection '%s' has 0 chunks.", retriever.collection_name)

        ranked_results = sorted(
            merged_by_chunk.values(),
            key=lambda item: item.score,
            reverse=True,
        )[:max_context_chunks]

        # Normalize ranks sequentially for downstream XML serialization & citations.
        normalized_results = [
            item.model_copy(update={"rank": idx})
            for idx, item in enumerate(ranked_results, start=1)
        ]

        trace = [*state.get("node_trace", []), "researcher"]
        logger.info(
            "[Researcher] Context pool now contains %d unique chunks across %d queries.",
            len(normalized_results),
            len(pending_queries),
        )
        return {
            "retrieved_results": normalized_results,
            "arxiv_ids_to_fetch": [],
            "pending_queries": [],
            "node_trace": trace,
        }

    return researcher_node

