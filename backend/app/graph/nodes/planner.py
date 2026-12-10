"""Node 1: Planner — decomposes complex research questions into retrieval subtasks."""

from __future__ import annotations

import logging
import re
from collections.abc import Callable

from backend.app.config import get_settings
from backend.app.graph.state import ResearchState
from backend.app.llm import GeminiClient
from backend.app.rag.arxiv_client import normalize_arxiv_id
from backend.app.schemas import PlannerOutput

logger = logging.getLogger(__name__)

_ARXIV_ID_RE = re.compile(r"\b(\d{4}\.\d{4,5}(?:v\d+)?)\b")

PLANNER_SYSTEM_PROMPT = """You are the Planner node in ResearchPilot, an evidence-grounded scientific research assistant.
Your job is to decompose a user's scientific research question into 2 to 5 focused, non-redundant literature retrieval subtasks.

Guidelines:
- Generate crisp search queries suitable for academic dense + BM25 hybrid retrieval (include exact model acronyms, training objective names, equations, or metric terms).
- For multi-paper comparison questions, emit separate focused subtasks for each paper/method as well as their direct comparison criteria (e.g., architecture, pre-training objective, scaling, benchmarks).
- Extract any explicit arXiv IDs (like 1706.03762 or 1810.04805) mentioned by the user into `arxiv_ids_to_fetch`."""


def make_planner_node(llm_client: GeminiClient) -> Callable[[ResearchState], dict]:
    """Create the LangGraph Planner node bound to `gemini-3.5-flash-lite`."""
    settings = get_settings()

    def planner_node(state: ResearchState) -> dict:
        query = state["query"]
        logger.info("[Planner] Decomposing query with %s: %s", settings.planner_verifier_model, query)

        plan = llm_client.generate_structured(
            model=settings.planner_verifier_model,
            system_instruction=PLANNER_SYSTEM_PROMPT,
            user_prompt=f"Decompose this scientific research question into retrieval subtasks:\n\n{query}",
            response_schema=PlannerOutput,
            temperature=0.0,
        )

        # Combine LLM-extracted and regex-matched arXiv IDs cleanly.
        explicit_ids = _ARXIV_ID_RE.findall(query)
        arxiv_ids = list(
            dict.fromkeys(
                normalize_arxiv_id(raw_id)
                for raw_id in [*plan.arxiv_ids_to_fetch, *explicit_ids]
                if raw_id.strip()
            )
        )
        pending_queries = list(dict.fromkeys(sub.search_query.strip() for sub in plan.subtasks if sub.search_query.strip()))
        if not pending_queries:
            pending_queries = [query]

        trace = [*state.get("node_trace", []), "planner"]
        logger.info("[Planner] Planned %d subtasks (explicit arXiv IDs: %s)", len(pending_queries), arxiv_ids)
        return {
            "subtasks": plan.subtasks,
            "pending_queries": pending_queries,
            "arxiv_ids_to_fetch": arxiv_ids,
            "iteration_count": 0,
            "node_trace": trace,
        }

    return planner_node

