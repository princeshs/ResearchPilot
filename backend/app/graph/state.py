"""Typed shared state definition for the ResearchPilot LangGraph workflow."""

from __future__ import annotations

from typing import TypedDict

from backend.app.schemas import (
    ClaimAudit,
    DraftedClaim,
    FinalResearchReport,
    RetrievalMode,
    RetrievalResult,
    SubtaskQuery,
    VerificationSummary,
)


class ResearchState(TypedDict, total=False):
    """Shared state passed across Planner -> Researcher -> Analyst/Writer -> Verifier."""

    query: str
    retrieval_mode: str
    top_k_per_query: int
    paper_scope: list[str]
    max_iterations: int
    iteration_count: int
    subtasks: list[SubtaskQuery]
    pending_queries: list[str]
    arxiv_ids_to_fetch: list[str]
    retrieved_results: list[RetrievalResult]
    draft_report: str
    drafted_claims: list[DraftedClaim]
    claim_audits: list[ClaimAudit]
    verification_summary: VerificationSummary | None
    should_retry: bool
    final_report: FinalResearchReport | None
    node_trace: list[str]


def create_initial_state(
    query: str,
    retrieval_mode: RetrievalMode | str = RetrievalMode.HYBRID_RERANK,
    top_k_per_query: int = 5,
    max_iterations: int = 2,
    paper_scope: list[str] | None = None,
) -> ResearchState:
    """Create a cleanly initialized `ResearchState` for a user research query."""
    return ResearchState(
        query=query,
        retrieval_mode=RetrievalMode(retrieval_mode).value,
        top_k_per_query=top_k_per_query,
        paper_scope=paper_scope or [],
        max_iterations=max_iterations,
        iteration_count=0,
        subtasks=[],
        pending_queries=[],
        arxiv_ids_to_fetch=[],
        retrieved_results=[],
        draft_report="",
        drafted_claims=[],
        claim_audits=[],
        verification_summary=None,
        should_retry=False,
        final_report=None,
        node_trace=[],
    )

