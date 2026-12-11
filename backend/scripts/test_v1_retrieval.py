"""End-to-end V1 verification: arXiv fetch -> Docling parse -> chunk -> Qdrant index -> search."""

from __future__ import annotations

import argparse
import hashlib
import logging
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

# Allow running directly via `python backend/scripts/test_v1_retrieval.py`.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fastapi.testclient import TestClient
from PIL import Image

from backend.app.api.main import IngestResponse, app
from backend.app.config import get_settings
from backend.app.rag.arxiv_client import ArxivClient
from backend.app.rag.retrieval import HybridRetriever
from backend.app.schemas import DocumentChunk, ParsedDocument, RetrievalMode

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
        assert chunk.arxiv_url.startswith(("https://arxiv.org/", "local://papers/")), f"Invalid arxiv_url: {chunk.arxiv_url}"
        assert 1 <= chunk.token_count <= max_tokens, (
            f"Chunk {chunk.chunk_id} exceeded max_tokens={max_tokens}: {chunk.token_count}"
        )
        lines = [line.strip() for line in chunk.text.splitlines() if line.strip()]
        assert not (len(lines) == 1 and lines[0].startswith("#")), (
            f"Orphan heading-only chunk emitted: {chunk.chunk_id} ({chunk.text!r})"
        )


def _verify_pdf_citation(pdf: Path, chunks: list[DocumentChunk]) -> DocumentChunk:
    """Find an indexed passage that matches text on its cited first page."""
    text = subprocess.check_output(
        ["pdftotext", "-f", "1", "-l", "1", str(pdf), "-"], text=True
    )
    source = re.findall(r"[a-z0-9]+", text.lower())
    excerpts = {tuple(source[i:i + 8]) for i in range(len(source) - 7)}
    for chunk in chunks:
        if chunk.page_number != 1:
            continue
        tokens = re.findall(r"[a-z0-9]+", chunk.text.lower())
        if any(tuple(tokens[i:i + 8]) in excerpts for i in range(len(tokens) - 7)):
            return chunk
    raise AssertionError(f"No indexed first-page passage matched {pdf.name}")


def _verify_ingestion(root: Path) -> None:
    settings = get_settings()
    papers = root / "papers"
    fixtures = root / "fixtures"
    cache = root / "arxiv.db"
    if settings.cache_db_path.is_file():
        with sqlite3.connect(settings.cache_db_path.resolve().as_uri() + "?mode=ro", uri=True) as source:
            with sqlite3.connect(cache) as target:
                source.backup(target)

    fixture_client = ArxivClient(papers_dir=fixtures, cache_db_path=cache)
    for paper_id in (*DEFAULT_PAPER_IDS, "2006.11239", "1505.04597"):
        local_pdf = settings.papers_dir / f"{paper_id}.pdf"
        if local_pdf.is_file():
            shutil.copyfile(local_pdf, fixtures / local_pdf.name)
        fixture_client.fetch_papers([paper_id])

    native_upload = fixtures / "2006.11239.pdf"
    scan_source = fixtures / "1505.04597.pdf"
    scan = root / "1505.04597-scan.pdf"
    image_prefix = root / "scan-page"
    subprocess.run(
        ["pdftoppm", "-f", "1", "-l", "1", "-r", "160", "-singlefile", "-png",
         str(scan_source), str(image_prefix)],
        check=True,
    )
    with Image.open(image_prefix.with_suffix(".png")) as image:
        image.convert("RGB").save(scan, resolution=160)
    assert not subprocess.check_output(["pdftotext", str(scan), "-"], text=True).strip()

    papers.mkdir()
    sources = {paper_id: fixtures / f"{paper_id}.pdf" for paper_id in DEFAULT_PAPER_IDS}
    for pdf in sources.values():
        shutil.copyfile(pdf, papers / pdf.name)
    native_id = f"upload-{hashlib.sha256(native_upload.read_bytes()).hexdigest()}"
    scan_id = f"upload-{hashlib.sha256(scan.read_bytes()).hexdigest()}"
    sources.update({native_id: native_upload, scan_id: scan_source})
    shared_filename = f"{DEFAULT_PAPER_IDS[0]}.pdf"
    environment = {
        "PAPERS_DIR": str(papers),
        "PARSED_DIR": str(root / "parsed"),
        "CACHE_DB_PATH": str(cache),
        "QDRANT_PATH": str(root / "qdrant"),
        "QDRANT_URL": "",
        "QDRANT_COLLECTION": "v1_smoke",
        "GEMINI_API_KEY": "",
    }
    with patch.dict(os.environ, environment):
        get_settings.cache_clear()
        try:
            with TestClient(app) as client:
                arxiv = client.post("/api/papers/ingest", json={"arxiv_ids": DEFAULT_PAPER_IDS})
                with native_upload.open("rb") as native_file, scan.open("rb") as scan_file:
                    uploads = client.post(
                        "/api/papers/ingest",
                        files=[
                            ("files", (shared_filename, native_file, "application/pdf")),
                            ("files", (shared_filename, scan_file, "application/pdf")),
                        ],
                    )

                results = []
                for response in (arxiv, uploads):
                    assert response.status_code == 200, response.text
                    results.extend(IngestResponse.model_validate(response.json()).papers)
                assert sorted(result.paper_id for result in results) == sorted(sources)
                assert (papers / shared_filename).read_bytes() == sources[DEFAULT_PAPER_IDS[0]].read_bytes()
                retriever = app.state.retriever
                points, next_page = retriever.client.scroll(
                    collection_name=retriever.collection_name,
                    limit=sum(result.chunks_indexed for result in results),
                )
                assert next_page is None
                chunks = [DocumentChunk.model_validate(point.payload) for point in points]
                _validate_chunks(chunks, max_tokens=get_settings().chunk_max_tokens)
                for result in results:
                    paper_chunks = [chunk for chunk in chunks if chunk.paper_id == result.paper_id]
                    assert len(paper_chunks) == result.chunks_indexed
                    assert all(
                        chunk.page_number <= result.total_pages
                        and all(page <= result.total_pages for page in chunk.page_numbers)
                        for chunk in paper_chunks
                    )
                    citation = _verify_pdf_citation(sources[result.paper_id], paper_chunks)
                    if result.paper_id == scan_id:
                        assert result.used_ocr and not result.low_text_density
                    print(
                        f"{result.paper_id}: {result.total_pages} pages, {len(paper_chunks)} chunks, "
                        f"OCR={result.used_ocr}, low_density={result.low_text_density}, "
                        f"checked {citation.chunk_id}",
                        flush=True,
                    )

                attention = ParsedDocument.model_validate_json(
                    (get_settings().parsed_dir / "1706.03762.json").read_text()
                )
                assert any(re.search(r"\|\s*:?-{3}", page.markdown) for page in attention.pages), (
                    "Expected a Markdown table in the Transformer paper"
                )
                assert any("$$Attention(Q, K, V" in page.markdown for page in attention.pages), (
                    "Expected the scaled dot-product attention equation"
                )
                print("Checked parsed Transformer table and attention equation.", flush=True)
                _verify_retrieval(retriever)
        finally:
            get_settings.cache_clear()


def _verify_retrieval(retriever: HybridRetriever) -> None:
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

logging.getLogger(__name__).info("V1 retrieval verification passed cleanly.")



def run_verification(skip_index: bool = False) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    )
    if skip_index:
        with HybridRetriever() as retriever:
            _verify_retrieval(retriever)
    else:
        with TemporaryDirectory(prefix="researchpilot-v1-") as directory:
            _verify_ingestion(Path(directory))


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

