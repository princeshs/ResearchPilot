"""Single-call LLM baseline runner (E1, E2, E3) using the fixed `gemini-4-hydrogen` generator."""

from __future__ import annotations

from collections.abc import Sequence

from backend.app.config import get_settings
from backend.app.llm import GeminiClient
from backend.app.rag.prompts import (
    UNTRUSTED_DATA_SECURITY_RULE,
    build_citation_entries,
    format_source_chunks_xml,
)
from backend.app.rag.retrieval import HybridRetriever
from backend.app.schemas import RetrievalMode, SingleCallReport

SINGLE_CALL_SYSTEM_PROMPT = f"""You are ResearchPilot, a rigorous scientific research assistant.
Answer the user's scientific question using ONLY the evidence inside the provided <source_chunk> tags.

{UNTRUSTED_DATA_SECURITY_RULE}

CITATION & GROUNDING RULES:
1. Cite every factual claim, architectural detail, training objective, equation, or numerical result inline using the exact format: [chunk_id | Title, p.X] (for example: [1810.04805::p3::c0008 | BERT, p.3]).
2. Do NOT fabricate paper titles, metrics, section numbers, or citations that are not present in <source_chunk> tags.
3. If the provided chunks lack sufficient evidence for part of the question, explicitly state that the evidence is missing or flag it as [Unsupported].
4. When comparing multiple papers, include a concise Markdown comparison table where appropriate.
5. If the supplied passages cannot answer any part of the question, start the report with [Abstained]."""


class SingleCallResearchRunner:
    """Single-pass RAG generator sharing `gemini-4-hydrogen` across E1, E2, and E3."""

    def __init__(
        self,
        retriever: HybridRetriever,
        llm_client: GeminiClient | None = None,
        model_name: str | None = None,
        thinking_level: str | None = None,
    ) -> None:
        settings = get_settings()
        self.retriever = retriever
        self.llm = llm_client or GeminiClient()
        self.model_name = model_name or settings.writer_model
        self.thinking_level = thinking_level or settings.writer_thinking_level

    def run(
        self,
        query: str,
        mode: RetrievalMode | str = RetrievalMode.HYBRID_RERANK,
        top_k: int = 8,
        candidate_k: int = 25,
        paper_ids: Sequence[str] | None = None,
    ) -> SingleCallReport:
        """Retrieve chunks under `mode` and generate a cited single-call Markdown answer."""
        active_mode = RetrievalMode(mode)
        results = self.retriever.search(
            query=query,
            top_k=top_k,
            mode=active_mode,
            candidate_k=candidate_k,
            paper_ids=paper_ids,
        )

        if not results:
            return SingleCallReport(
                query=query,
                mode=active_mode,
                model=self.model_name,
                report_markdown=(
                    "No retrieved passages met the reranker confidence threshold for this query. "
                    "Abstaining cleanly rather than generating ungrounded claims. [Unsupported]"
                ),
                retrieved_results=[],
                citations=[],
            )

        evidence_xml = format_source_chunks_xml(results)
        user_prompt = (
            f"RESEARCH QUESTION:\n{query}\n\n"
            f"RETRIEVED EVIDENCE:\n{evidence_xml}\n\n"
            "Write a clear, comparative, evidence-grounded Markdown response with inline "
            "[chunk_id | Title, p.X] citations."
        )

        report_markdown = self.llm.generate_text(
            model=self.model_name,
            system_instruction=SINGLE_CALL_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            temperature=0.1,
            thinking_level=self.thinking_level,
        )

        return SingleCallReport(
            query=query,
            mode=active_mode,
            model=self.model_name,
            report_markdown=report_markdown,
            retrieved_results=results,
            citations=build_citation_entries(results),
        )

