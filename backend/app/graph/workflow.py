"""Compiled 4-node LangGraph workflow with Writer-before-Verifier ordering and retry cap."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from typing import Any, Literal

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from backend.app.config import get_settings
from backend.app.graph.nodes.planner import make_planner_node
from backend.app.graph.nodes.researcher import make_researcher_node
from backend.app.graph.nodes.verifier import make_verifier_node
from backend.app.graph.nodes.writer import make_writer_node
from backend.app.graph.state import ResearchState, create_initial_state
from backend.app.llm import GeminiClient
from backend.app.rag.arxiv_client import ArxivClient
from backend.app.rag.chunking import SectionAwareChunker
from backend.app.rag.ingestion import DoclingPDFIngestor
from backend.app.rag.retrieval import HybridRetriever
from backend.app.schemas import FinalResearchReport, RetrievalMode


def route_after_verifier(state: ResearchState) -> Literal["researcher", "__end__"]:
    """Route back to Researcher when unverified claims remain below retry cap, else terminate."""
    if state.get("should_retry", False):
        return "researcher"
    return END


def build_research_graph(
    retriever: HybridRetriever,
    llm_client: GeminiClient | None = None,
    arxiv_client: ArxivClient | None = None,
    ingestor: DoclingPDFIngestor | None = None,
    chunker: SectionAwareChunker | None = None,
    writer_model: str | None = None,
    allow_arxiv_ingestion: bool = True,
    max_context_chunks: int = 24,
    graph_candidates: Callable[[str, Sequence[str]], list[str]] | None = None,
) -> CompiledStateGraph[Any, Any, Any, Any]:
    """Compile the 4-node LangGraph state machine (`planner -> researcher -> writer -> verifier`)."""
    active_llm = llm_client or GeminiClient()
    active_arxiv = (arxiv_client or ArxivClient()) if allow_arxiv_ingestion else None

    builder = StateGraph(ResearchState)
    builder.add_node("planner", make_planner_node(active_llm))
    builder.add_node(
        "researcher",
        make_researcher_node(
            retriever=retriever,
            arxiv_client=active_arxiv,
            ingestor=ingestor,
            chunker=chunker,
            max_context_chunks=max_context_chunks,
            graph_candidates=graph_candidates,
        ),
    )
    builder.add_node("writer", make_writer_node(active_llm, model_name=writer_model))
    builder.add_node("verifier", make_verifier_node(active_llm))

    builder.add_edge(START, "planner")
    builder.add_edge("planner", "researcher")
    builder.add_edge("researcher", "writer")
    builder.add_edge("writer", "verifier")
    builder.add_conditional_edges(
        "verifier",
        route_after_verifier,
        {
            "researcher": "researcher",
            END: END,
        },
    )

    return builder.compile()


def stream_research(
    graph: CompiledStateGraph[Any, Any, Any, Any],
    query: str,
    retrieval_mode: RetrievalMode | str = RetrievalMode.HYBRID_RERANK,
    top_k_per_query: int = 5,
    max_iterations: int | None = None,
) -> Iterator[tuple[str, dict[str, Any]]]:
    """Stream `(node_name, state_update)` tuples across every LangGraph transition."""
    settings = get_settings()
    resolved_max_iter = (
        max_iterations if max_iterations is not None else settings.max_verification_iterations
    )
    initial_state = create_initial_state(
        query=query,
        retrieval_mode=retrieval_mode,
        top_k_per_query=top_k_per_query,
        max_iterations=resolved_max_iter,
    )
    for event in graph.stream(initial_state, stream_mode="updates"):
        for node_name, state_update in event.items():
            yield node_name, state_update


def run_research(
    graph: CompiledStateGraph[Any, Any, Any, Any],
    query: str,
    retrieval_mode: RetrievalMode | str = RetrievalMode.HYBRID_RERANK,
    top_k_per_query: int = 5,
    max_iterations: int | None = None,
) -> FinalResearchReport:
    """Execute the full research workflow synchronously and return `FinalResearchReport`."""
    settings = get_settings()
    resolved_max_iter = (
        max_iterations if max_iterations is not None else settings.max_verification_iterations
    )
    initial_state = create_initial_state(
        query=query,
        retrieval_mode=retrieval_mode,
        top_k_per_query=top_k_per_query,
        max_iterations=resolved_max_iter,
    )
    final_state = graph.invoke(initial_state)
    report = final_state.get("final_report")
    if report is None:
        raise RuntimeError("LangGraph workflow completed without producing `final_report`.")
    return report

