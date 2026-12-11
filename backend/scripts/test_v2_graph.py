"""End-to-end V2 verification: Part A polish, loop-safety check, 4-node LangGraph, baseline, and SSE."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fastapi.testclient import TestClient

from backend.app.api.main import app
from backend.app.config import get_settings
from backend.app.graph.workflow import build_research_graph, stream_research
from backend.app.llm import GeminiClient, MissingGeminiAPIKeyError
from backend.app.rag.arxiv_client import ArxivClient
from backend.app.rag.chunking import SectionAwareChunker
from backend.app.rag.ingestion import DoclingPDFIngestor
from backend.app.rag.retrieval import HybridRetriever
from backend.app.rag.single_call import SingleCallResearchRunner
from backend.app.schemas import (
    ClaimAudit,
    DraftedClaim,
    PaperMetadata,
    ParsedDocument,
    ParsedPage,
    PlannerOutput,
    RetrievalMode,
    SubtaskQuery,
    VerificationStatus,
    VerifierOutput,
    WriterOutput,
)

DEFAULT_TEST_QUERY = "Compare the architecture and training objectives of BERT and T5."


def _verify_part_a_chunk_merge_and_cache() -> None:
    """Verify trailing <40-token chunk merging and ParsedDocument JSON caching."""
    chunker = SectionAwareChunker()
    long_para = " ".join(["attention mechanism scales dot product scores"] * 48)
    trailing_para = "This concluding sentence summarizes the scaling factor cleanly."
    synthetic_doc = ParsedDocument(
        paper_id="synthetic_test",
        title="Synthetic Test Paper",
        total_pages=1,
        total_chars=len(long_para) + len(trailing_para),
        avg_chars_per_page=float(len(long_para) + len(trailing_para)),
        pages=[
            ParsedPage(
                page_number=1,
                markdown=f"## 1 Method\n\n{long_para}\n\n{trailing_para}",
                char_count=len(long_para) + len(trailing_para),
            )
        ],
    )
    paper = PaperMetadata(
        paper_id="synthetic_test",
        title="Synthetic Test Paper",
        arxiv_url="https://arxiv.org/abs/0000.00000",
        pdf_url="https://arxiv.org/pdf/0000.00000.pdf",
    )
    chunks = chunker.chunk_document(synthetic_doc, paper=paper)
    assert len(chunks) == 1, f"Expected trailing <40-token chunk to merge into 1 chunk, got {len(chunks)}"
    assert chunks[0].token_count <= chunker.max_tokens
    assert "concluding sentence" in chunks[0].text

    ingestor = DoclingPDFIngestor()
    arxiv_client = ArxivClient()
    for pid in ("1706.03762", "1810.04805", "1910.10683"):
        pdf_path = arxiv_client.papers_dir / f"{pid}.pdf"
        cache_path = ingestor.parsed_dir / f"{pid}.json"
        if pdf_path.is_file():
            meta = arxiv_client.fetch_metadata(pid)
            t0 = time.perf_counter()
            parsed = ingestor.parse_pdf(pdf_path, paper=meta)
            dt = time.perf_counter() - t0
            assert cache_path.is_file(), f"Expected parsed cache JSON at {cache_path}"
            t1 = time.perf_counter()
            cached_again = ingestor.parse_pdf(pdf_path, paper=meta)
            cache_dt = time.perf_counter() - t1
            assert cached_again.total_pages == parsed.total_pages
            print(
                f"  - Parsed cache verified for {pid}: {cache_path.name} "
                f"(first={dt:.2f}s, cache_hit={cache_dt*1000:.1f}ms)"
            )


def _verify_bounded_retry_loop(retriever: HybridRetriever) -> None:
    """Verify the Verifier retry cap (max 2 retries) and `[Unsupported]` tagging deterministically."""

    class _LoopingStubLLM(GeminiClient):
        def __init__(self) -> None:
            super().__init__(api_key="stub")

        def generate_structured(self, *, response_schema, **kwargs):  # type: ignore[override]
            if response_schema is PlannerOutput:
                return PlannerOutput(
                    subtasks=[
                        SubtaskQuery(
                            subtask_id="S1",
                            rationale="Check BERT pre-training",
                            search_query="BERT masked language modeling",
                        )
                    ]
                )
            if response_schema is WriterOutput:
                return WriterOutput(
                    report_markdown="BERT uses masked language modeling. Unverified claim X. Omitted claim Y.",
                    claims=[
                        DraftedClaim(
                            claim_id="C1",
                            statement="Unverified claim X",
                            cited_chunk_ids=[],
                        ),
                        DraftedClaim(claim_id="C2", statement="Omitted claim Y", cited_chunk_ids=[]),
                    ],
                )
            if response_schema is VerifierOutput:
                return VerifierOutput(
                    audits=[
                        ClaimAudit(
                            claim_id="C1",
                            statement="Unverified claim X",
                            status=VerificationStatus.SUPPORTED,
                            evidence_chunk_ids=["missing-chunk"],
                            rationale="Invalid citation in the fixture.",
                            suggested_followup_query="BERT pre-training objective",
                        )
                    ],
                    followup_queries=["BERT pre-training objective"],
                    needs_re_retrieval=True,
                )
            raise AssertionError(f"Unexpected schema: {response_schema}")

    graph = build_research_graph(retriever=retriever, llm_client=_LoopingStubLLM())
    transitions: list[str] = []
    final_report = None
    for node_name, update in stream_research(
        graph=graph,
        query="Test retry cap",
        retrieval_mode=RetrievalMode.HYBRID,
        top_k_per_query=2,
        max_iterations=2,
    ):
        transitions.append(node_name)
        if node_name == "verifier" and update.get("final_report") is not None:
            final_report = update["final_report"]

    expected = [
        "planner",
        "researcher",
        "writer",
        "verifier",
        "researcher",
        "writer",
        "verifier",
        "researcher",
        "writer",
        "verifier",
    ]
    assert transitions == expected, f"Unexpected bounded loop transitions: {transitions}"
    assert final_report is not None
    assert final_report.iterations_executed == 2
    assert [(claim.claim_id, claim.status, claim.evidence_chunk_ids) for claim in final_report.claims] == [
        ("C1", VerificationStatus.UNSUPPORTED, []),
        ("C2", VerificationStatus.UNSUPPORTED, []),
    ]
    assert "[Unsupported]" in final_report.report_markdown
    print(f"  - Bounded retry loop verified: {' -> '.join(transitions)} (iterations=2, tagged [Unsupported])")


def _verify_fastapi_health() -> None:
    """Verify FastAPI lifespan and `GET /api/health`."""
    with TestClient(app) as client:
        resp = client.get("/api/health")
        assert resp.status_code == 200, f"Unexpected health status: {resp.status_code}"
        payload = resp.json()
        print(
            f"  - GET /api/health -> status={payload['status']}, "
            f"indexed_chunks={payload['indexed_chunks']}, "
            f"gemini_configured={payload['gemini_configured']}"
        )


def _verify_sse_endpoint(query: str, writer_model: str | None) -> None:
    """Verify `POST /api/research/stream` emits live SSE node transitions and final report JSON."""
    with TestClient(app) as client:
        if writer_model:
            app.state.graph = build_research_graph(
                retriever=app.state.retriever,
                llm_client=app.state.llm_client,
                arxiv_client=app.state.arxiv_client,
                ingestor=app.state.ingestor,
                chunker=app.state.chunker,
                writer_model=writer_model,
            )

        events: list[tuple[str, dict]] = []
        with client.stream(
            "POST",
            "/api/research/stream",
            json={
                "query": query,
                "retrieval_mode": "hybrid_rerank",
                "top_k_per_query": 3,
                "max_iterations": 2,
            },
        ) as response:
            assert response.status_code == 200, f"Unexpected SSE status: {response.status_code}"
            current_event = ""
            for line in response.iter_lines():
                if line.startswith("event: "):
                    current_event = line.removeprefix("event: ").strip()
                elif line.startswith("data: "):
                    data = json.loads(line.removeprefix("data: ").strip())
                    events.append((current_event, data))

        event_names = [ev for ev, _ in events]
        assert "node_transition" in event_names, f"Missing node_transition SSE events: {event_names}"
        assert "final_report" in event_names, f"Missing final_report SSE event: {event_names}"
        assert "done" in event_names, f"Missing done SSE event: {event_names}"
        node_sequence = [data["node"] for ev, data in events if ev == "node_transition"]
        print(f"  - POST /api/research/stream SSE verified: events={len(events)}, nodes={node_sequence}")


def run_v2_verification(
    query: str = DEFAULT_TEST_QUERY,
    writer_model: str | None = None,
    verify_sse: bool = False,
) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    )
    settings = get_settings()
    active_writer = writer_model or settings.writer_model

    print("\n=== [1/5] Verifying Part A (Parsed JSON Cache & Trailing <40-Token Merge) ===")
    _verify_part_a_chunk_merge_and_cache()

    print("\n=== [2/5] Verifying Deterministic Bounded Retry Routing (max_iterations=2) ===")
    with HybridRetriever() as retriever:
        assert retriever.count_chunks() > 0, (
            "Qdrant collection is empty. Run `backend/.venv/bin/python backend/scripts/test_v1_retrieval.py` first."
        )
        _verify_bounded_retry_loop(retriever)

    print("\n=== [3/5] Verifying FastAPI App & /api/health ===")
    _verify_fastapi_health()

    print(f"\n=== [4/5] Running V2 4-Node LangGraph Workflow ===")
    print(f"  Query : {query}")
    print(f"  Models: Planner/Verifier={settings.planner_verifier_model}, Writer={active_writer}")

    llm_client = GeminiClient()
    if not llm_client.is_configured:
        print(
            "\n[!] GEMINI_API_KEY is not set in `.env`.\n"
            "    Action needed: Add `GEMINI_API_KEY=<your_google_ai_studio_key>` to `.env` "
            "(see `.env.example`) and re-run:\n"
            "    backend/.venv/bin/python backend/scripts/test_v2_graph.py"
        )
        try:
            with HybridRetriever() as retriever:
                graph = build_research_graph(
                    retriever=retriever,
                    llm_client=llm_client,
                    writer_model=active_writer,
                )
                for _ in stream_research(graph, query=query):
                    pass
        except MissingGeminiAPIKeyError as exc:
            print(f"  - Verified graceful MissingGeminiAPIKeyError guard: {exc}")
        return

    with HybridRetriever() as retriever:
        graph = build_research_graph(
            retriever=retriever,
            llm_client=llm_client,
            writer_model=active_writer,
        )
        final_report = None
        transitions: list[str] = []
        current_iter = 0

        for node_name, update in stream_research(
            graph=graph,
            query=query,
            retrieval_mode=RetrievalMode.HYBRID_RERANK,
            top_k_per_query=5,
            max_iterations=settings.max_verification_iterations,
        ):
            transitions.append(node_name)
            if "iteration_count" in update:
                current_iter = int(update["iteration_count"])
            print(f"  -> Transition: {node_name:<10} | iter={current_iter}")
            if node_name == "verifier" and update.get("final_report") is not None:
                final_report = update["final_report"]

        assert final_report is not None, "Workflow completed without emitting a FinalResearchReport."

        # Verify single-call baseline runner shares the same generator cleanly.
        baseline = SingleCallResearchRunner(
            retriever=retriever,
            llm_client=llm_client,
            model_name=active_writer,
        ).run(
            query="How does BERT pre-training differ from T5?",
            mode=RetrievalMode.HYBRID,
            top_k=4,
        )
        assert baseline.report_markdown and len(baseline.retrieved_results) == 4
        print(
            f"  - SingleCallResearchRunner verified ({baseline.mode.value}, "
            f"{baseline.model}, chars={len(baseline.report_markdown)})"
        )

    if verify_sse:
        print("\n=== [5/5] Verifying POST /api/research/stream (SSE) ===")
        _verify_sse_endpoint(query=query, writer_model=active_writer)
    else:
        print("\n=== [5/5] Skipping live SSE HTTP test (pass --verify-sse to run) ===")

    summary = final_report.verification_summary
    print("\n=== Workflow Verification Summary ===")
    print(f"  Node transitions   : {' -> '.join(transitions)}")
    print(f"  Iterations executed: {final_report.iterations_executed}")
    print(
        f"  Verification status: total={summary.total_claims}, "
        f"Supported={summary.supported}, "
        f"Partially Supported={summary.partially_supported}, "
        f"Unsupported={summary.unsupported}, "
        f"Contradicted={summary.contradicted}"
    )
    print(f"  Unique citations   : {len(final_report.citations)}")

    print("\n=== Final Cited Report ===\n")
    print(final_report.report_markdown)


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify ResearchPilot V2 LangGraph & FastAPI SSE.")
    parser.add_argument("--query", default=DEFAULT_TEST_QUERY, help="Research question to execute.")
    parser.add_argument(
        "--writer-model",
        default=None,
        help="Optional override for the Writer/SingleCall generator model (defaults to Settings.writer_model).",
    )
    parser.add_argument(
        "--verify-sse",
        action="store_true",
        help="Also run an end-to-end POST /api/research/stream SSE test via FastAPI TestClient.",
    )
    args = parser.parse_args()
    run_v2_verification(
        query=args.query,
        writer_model=args.writer_model,
        verify_sse=args.verify_sse,
    )


if __name__ == "__main__":
    main()
