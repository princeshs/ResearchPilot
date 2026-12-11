"""Node 3: Analyst & Writer — drafts structured report and claims using the configured writer model."""

from __future__ import annotations

import logging
from collections.abc import Callable

from backend.app.config import get_settings
from backend.app.graph.state import ResearchState
from backend.app.llm import GeminiClient
from backend.app.rag.prompts import UNTRUSTED_DATA_SECURITY_RULE, format_source_chunks_xml
from backend.app.schemas import DraftedClaim, WriterOutput

logger = logging.getLogger(__name__)

ABSTENTION_REPORT = (
    "No retrieved passages met the reranker confidence threshold for this query. "
    "Abstaining cleanly rather than generating ungrounded claims. [Unsupported]"
)

WRITER_SYSTEM_PROMPT = f"""You are the Analyst & Writer node in ResearchPilot, an evidence-grounded scientific research assistant.
Synthesize a rigorous, well-structured Markdown report answering the user's question using ONLY the retrieved passages inside <source_chunk> tags.

{UNTRUSTED_DATA_SECURITY_RULE}

GROUNDING & OUTPUT RULES:
1. Every factual assertion, architecture detail, training objective, equation, or quantitative result MUST include inline citations in the exact format: [chunk_id | Title, p.X] (for example: [1810.04805::p3::c0008 | BERT, p.3]).
2. Use concise Markdown headings and a comparative Markdown table whenever comparing multiple models or papers.
3. In `claims`, enumerate each concrete scientific claim made in `report_markdown` with a unique `claim_id` (C1, C2, ...), exact `statement`, and `cited_chunk_ids`.
4. NEVER invent facts, metrics, equations, or chunk IDs not present in <source_chunk>. If evidence is missing for a specific point, explicitly note that it is missing rather than guessing.
5. If previous Verifier feedback is provided, revise the draft to resolve Unsupported/Contradicted/Partially Supported claims using the newly retrieved chunks, or omit/qualify claims that still lack proof.
6. If the supplied passages cannot answer any part of the question, start the report with [Abstained]."""


def make_writer_node(
    llm_client: GeminiClient,
    model_name: str | None = None,
) -> Callable[[ResearchState], dict]:
    """Create the LangGraph Analyst & Writer node using the configured writer model or an explicit override."""
    settings = get_settings()
    active_model = model_name or settings.writer_model

    def writer_node(state: ResearchState) -> dict:
        query = state["query"]
        subtasks = state.get("subtasks", [])
        retrieved_results = state.get("retrieved_results", [])
        prior_audits = state.get("claim_audits", [])
        iteration = int(state.get("iteration_count", 0))

        if not retrieved_results:
            logger.warning("[Writer] Abstaining: 0 retrieved passages met confidence threshold.")
            trace = [*state.get("node_trace", []), "writer"]
            return {
                "draft_report": ABSTENTION_REPORT,
                "drafted_claims": [
                    DraftedClaim(
                        claim_id="C1",
                        statement="No supporting passages exceeded the reranker confidence threshold.",
                        cited_chunk_ids=[],
                    )
                ],
                "node_trace": trace,
            }

        subtask_lines = "\n".join(
            f"- {sub.subtask_id}: {sub.search_query} ({sub.rationale})"
            for sub in subtasks
        )
        evidence_xml = format_source_chunks_xml(retrieved_results)

        revision_block = ""
        if iteration > 0 and prior_audits:
            flagged = [
                f"- [{audit.claim_id}] ({audit.status.value}) {audit.statement} | Verifier note: {audit.rationale}"
                for audit in prior_audits
                if audit.status.value != "Supported"
            ]
            if flagged:
                revision_block = (
                    "\n\nPREVIOUS VERIFIER AUDIT FEEDBACK (MUST ADDRESS IN THIS REVISION):\n"
                    + "\n".join(flagged)
                )

        user_prompt = (
            f"RESEARCH QUESTION:\n{query}\n\n"
            f"PLANNED SUBTASKS:\n{subtask_lines or '- Direct answer'}\n\n"
            f"RETRIEVED EVIDENCE:\n{evidence_xml}"
            f"{revision_block}\n\n"
            "Draft the comparative Markdown report with inline [chunk_id | Title, p.X] citations "
            "and list the drafted atomic claims for post-draft verification."
        )

        logger.info(
            "[Writer] Drafting report with %s (thinking_level=%s, iter=%d, chunks=%d)",
            active_model,
            settings.writer_thinking_level,
            iteration,
            len(retrieved_results),
        )
        writer_out = llm_client.generate_structured(
            model=active_model,
            system_instruction=WRITER_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            response_schema=WriterOutput,
            temperature=0.1,
            thinking_level=settings.writer_thinking_level,
        )

        trace = [*state.get("node_trace", []), "writer"]
        logger.info("[Writer] Drafted report (%d chars) with %d claims.", len(writer_out.report_markdown), len(writer_out.claims))
        return {
            "draft_report": writer_out.report_markdown,
            "drafted_claims": writer_out.claims,
            "node_trace": trace,
        }

    return writer_node

