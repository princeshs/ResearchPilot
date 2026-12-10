"""End-to-end V1 verification: arXiv fetch -> Docling parse -> chunk -> Qdrant index -> search."""

from __future__ import annotations

import argparse
import logging
import statistics
import sys
import time
from pathlib import Path

# Allow running directly via `python backend/scripts/test_v1_retrieval.py`.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.rag.arxiv_client import ArxivClient
from backend.app.rag.chunking import SectionAwareChunker
from backend.app.rag.ingestion import DoclingPDFIngestor
from backend.app.rag.retrieval import HybridRetriever
from backend.app.schemas import DocumentChunk, RetrievalMode

DEFAULT_PAPER_IDS = [
    "1706.03762",  # Attention Is All You Need
    "1810.04805",  # BERT
    "1910.10683",  # T5
]
DEFAULT_QUERY = "How does scaled dot-product attention work and why is it scaled by sqrt(d_k)?"


def _validate_chunks(chunks: list[DocumentChunk], max_tokens: int) -> None:
    """Verify strict token-window and provenance metadata invariants on every chunk."""
    assert chunks, "Expected at least one chunk to be generated."
    seen_ids: set[str] = set()
    for chunk in chunks:
        assert chunk.chunk_id and chunk.chunk_id not in seen_ids, f"Duplicate/empty chunk_id: {chunk.chunk_id}"
        seen_ids.add(chunk.chunk_id)
        assert chunk.paper_id, "Missing paper_id"
        assert chunk.title, "Missing title"
        assert chunk.section, "Missing section"
        assert chunk.page_number >= 1, f"Invalid page_number: {chunk.page_number}"
        assert chunk.arxiv_url.startswith("https://arxiv.org/"), f"Invalid arxiv_url: {chunk.arxiv_url}"
        assert 1 <= chunk.token_count <= max_tokens, (
            f"Chunk {chunk.chunk_id} exceeded max_tokens={max_tokens}: {chunk.token_count}"
        )
        lines = [line.strip() for line in chunk.text.splitlines() if line.strip()]
        assert not (len(lines) == 1 and lines[0].startswith("#")), (
            f"Orphan heading-only chunk emitted: {chunk.chunk_id} ({chunk.text!r})"
        )


def run_verification(skip_index: bool = False) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    )
    logger = logging.getLogger("test_v1_retrieval")

    arxiv_client = ArxivClient()
    ingestor = DoclingPDFIngestor()
    chunker = SectionAwareChunker()

    print("\n=== [1/4] Fetching Transformer Papers via ArxivClient ===")
    papers = arxiv_client.fetch_papers(DEFAULT_PAPER_IDS, download_pdfs=True)
    for paper in papers:
        print(f"  - {paper.paper_id} | {paper.title} -> {paper.pdf_path}")

    all_chunks: list[DocumentChunk] = []
    if not skip_index:
        print("\n=== [2/4] Parsing PDFs with Docling & Section-Aware Chunking ===")
        for paper in papers:
            assert paper.pdf_path is not None
            t0 = time.perf_counter()
            parsed = ingestor.parse_pdf(paper.pdf_path, paper=paper)
            parse_sec = time.perf_counter() - t0

            paper_chunks = chunker.chunk_document(parsed, paper=paper)
            _validate_chunks(paper_chunks, max_tokens=chunker.max_tokens)
            all_chunks.extend(paper_chunks)

            token_counts = [c.token_count for c in paper_chunks]
            print(
                f"  - {paper.paper_id}: {parsed.total_pages} pages, "
                f"{parsed.avg_chars_per_page:.1f} chars/page, OCR={parsed.used_ocr}, "
                f"low_density={parsed.low_text_density}, parse={parse_sec:.1f}s | "
                f"chunks={len(paper_chunks)} "
                f"(tokens min={min(token_counts)}, median={int(statistics.median(token_counts))}, "
                f"max={max(token_counts)})"
            )

        _validate_chunks(all_chunks, max_tokens=chunker.max_tokens)
        print(f"  Total validated chunks: {len(all_chunks)} (all <= {chunker.max_tokens} tokens)")

    print("\n=== [3/4] Indexing & Verifying Qdrant Modes (E1 / E2 / E3) ===")
    with HybridRetriever() as retriever:
        if not skip_index:
            t0 = time.perf_counter()
            retriever.ensure_collection(recreate=True)
            indexed_count = retriever.index_chunks(all_chunks)
            print(f"  Indexed {indexed_count} chunks in {time.perf_counter() - t0:.2f}s")
        else:
            print(f"  Using existing index ({retriever.count_chunks()} chunks)")

        assert retriever.count_chunks() > 0, "Qdrant collection is empty."

        print(f"\n=== [4/4] Querying: \"{DEFAULT_QUERY}\" ===")
        mode_results = {}
        for mode in (
            RetrievalMode.VECTOR_ONLY,
            RetrievalMode.HYBRID,
            RetrievalMode.HYBRID_RERANK,
        ):
            t0 = time.perf_counter()
            results = retriever.search(DEFAULT_QUERY, top_k=5, mode=mode, candidate_k=25)
            elapsed_ms = (time.perf_counter() - t0) * 1000
            assert len(results) == 5, f"Expected 5 results for {mode.value}, got {len(results)}"
            mode_results[mode] = results
            top = results[0]
            print(
                f"  [{mode.value:<13}] {elapsed_ms:6.1f} ms | top-1: "
                f"{top.chunk.paper_id} p.{top.chunk.page_number} ({top.chunk.section}) "
                f"score={top.score:.4f}"
            )

        reranked = mode_results[RetrievalMode.HYBRID_RERANK]
        assert any(r.chunk.paper_id == "1706.03762" for r in reranked), (
            "Expected Attention Is All You Need (1706.03762) in top-5 reranked results."
        )

        print("\n=== Top-5 Reranked Passages (hybrid_rerank) ===")
        for res in reranked:
            snippet = " ".join(res.chunk.text.split())
            if len(snippet) > 360:
                snippet = snippet[:357] + "..."
            print(
                f"\n#{res.rank} | reranker_score={res.rerank_score:.4f} "
                f"(rrf={res.retrieval_score:.4f}) | tokens={res.chunk.token_count}"
            )
            print(f"   title      : {res.chunk.title}")
            print(f"   section    : {res.chunk.section}")
            print(f"   page_number: {res.chunk.page_number} (spanned: {res.chunk.page_numbers})")
            print(f"   chunk_id   : {res.chunk.chunk_id}")
            print(f"   arxiv_url  : {res.chunk.arxiv_url}")
            print(f"   passage    : {snippet}")

    logger.info("V1 retrieval verification passed cleanly.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify ResearchPilot V1 ingestion & hybrid retrieval.")
    parser.add_argument(
        "--skip-index",
        action="store_true",
        help="Skip PDF parsing/indexing and query the existing Qdrant collection.",
    )
    args = parser.parse_args()
    run_verification(skip_index=args.skip_index)


if __name__ == "__main__":
    main()

