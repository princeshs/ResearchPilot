"""Node 4: Verifier — audits drafted claims against retrieved chunks and controls retry routing."""

from __future__ import annotations

import logging
from collections.abc import Callable

from backend.app.config import get_settings
from backend.app.graph.state import ResearchState
from backend.app.llm import GeminiClient
from backend.app.rag.prompts import (
    UNTRUSTED_DATA_SECURITY_RULE,
    build_citation_entries,
    format_source_chunks_xml,
)
from backend.app.schemas import (
    ClaimAudit,
    FinalResearchReport,
    VerificationStatus,
    VerificationSummary,
    VerifierOutput,
)

logger = logging.getLogger(__name__)

VERIFIER_SYSTEM_PROMPT = f"""You are the post-draft Verifier node in ResearchPilot.
Your task is to audit EVERY drafted claim strictly against the retrieved <source_chunk> evidence.

{UNTRUSTED_DATA_SECURITY_RULE}

VERIFICATION TAXONOMY (classify each claim into exactly one status):
- "Supported": Every factual detail, number, method, and relationship in the claim is directly entailed by the cited/retrieved <source_chunk> passages.
- "Partially Supported": Core idea is backed by retrieved chunks, but part of the claim (e.g., an extra metric, missing condition, or minor comparison) lacks direct proof in the chunks.
- "Unsupported": The retrieved chunks do NOT contain sufficient evidence to verify the claim.
- "Contradicted": One or more retrieved chunks directly contradict the claim.

RULES:
1. Only list chunk IDs in `evidence_chunk_ids` that actually appear as `id="..."` on <source_chunk> tags above.
2. If any key claim is "Unsupported" or "Contradicted", set `needs_re_retrieval = true` and provide concise, high-signal `followup_queries` (1-3 queries) targeting the missing proof.
3. Be strict and objective: a retrieved paper does not prove a claim unless the passage text itself backs the statement."""


def _annotate_unverified_claims(report_markdown: str, audits: list[ClaimAudit]) -> str:
    """Explicitly tag unverified claims (`Unsupported` / `Contradicted`) in the final report."""
    flagged = [
        audit
        for audit in audits
        if audit.status in (VerificationStatus.UNSUPPORTED, VerificationStatus.CONTRADICTED)
    ]

    annotated = report_markdown.strip()
    if flagged:
        # Attempt inline tagging where claim text matches verbatim, and always append a clear audit block.
        for audit in flagged:
            snippet = audit.statement.strip().rstrip(".")
            if snippet and snippet in annotated and "[Unsupported]" not in annotated[annotated.find(snippet) : annotated.find(snippet) + len(snippet) + 25]:
                tag = "[Unsupported]" if audit.status == VerificationStatus.UNSUPPORTED else "[Contradicted | Unsupported]"
                annotated = annotated.replace(snippet, f"{snippet} {tag}", 1)

    audit_lines = [
        "",
        "---",
        "### Verification Audit Summary",
        "| Claim ID | Status | Evidence Chunks | Statement |",
        "|---|---|---|---|",
    ]
    for audit in audits:
        status_label = (
            f"**{audit.status.value} [Unsupported]**"
            if audit.status in (VerificationStatus.UNSUPPORTED, VerificationStatus.CONTRADICTED)
            else audit.status.value
        )
        ev = ", ".join(audit.evidence_chunk_ids) if audit.evidence_chunk_ids else "None"
        clean_stmt = audit.statement.replace("|", "\\|").replace("\n", " ")
        audit_lines.append(f"| {audit.claim_id} | {status_label} | `{ev}` | {clean_stmt} |")

    return annotated + "\n" + "\n".join(audit_lines)


def make_verifier_node(llm_client: GeminiClient) -> Callable[[ResearchState], dict]:
    """Create the LangGraph Verifier node bound to `gemini-3.5-flash-lite`."""
    settings = get_settings()

    def verifier_node(state: ResearchState) -> dict:
        query = state["query"]
        draft_report = state.get("draft_report", "")
        drafted_claims = state.get("drafted_claims", [])
        retrieved_results = state.get("retrieved_results", [])
        current_iter = int(state.get("iteration_count", 0))
        max_iters = int(state.get("max_iterations", settings.max_verification_iterations))

        valid_chunk_ids = {res.chunk.chunk_id for res in retrieved_results}
        evidence_xml = format_source_chunks_xml(retrieved_results)
        claims_text = "\n".join(
            f"- {c.claim_id}: {c.statement} (cited: {', '.join(c.cited_chunk_ids) or 'none'})"
            for c in drafted_claims
        )

        user_prompt = (
            f"RESEARCH QUESTION:\n{query}\n\n"
            f"DRAFT REPORT:\n{draft_report}\n\n"
            f"CLAIMS TO AUDIT:\n{claims_text or '- No explicit claims extracted; audit main assertions in the draft report.'}\n\n"
            f"RETRIEVED EVIDENCE:\n{evidence_xml}\n\n"
            "Audit each claim strictly into Supported, Partially Supported, Unsupported, or Contradicted."
        )

        logger.info(
            "[Verifier] Auditing %d drafted claims with %s (iter=%d/%d)",
            len(drafted_claims),
            settings.planner_verifier_model,
            current_iter,
            max_iters,
        )
        verifier_out = llm_client.generate_structured(
            model=settings.planner_verifier_model,
            system_instruction=VERIFIER_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            response_schema=VerifierOutput,
            temperature=0.0,
        )

        audits_by_id: dict[str, ClaimAudit] = {}
        for audit in verifier_out.audits:
            clean_ids = list(dict.fromkeys(cid for cid in audit.evidence_chunk_ids if cid in valid_chunk_ids))
            update: dict[str, object] = {"evidence_chunk_ids": clean_ids}
            if not clean_ids and audit.status != VerificationStatus.UNSUPPORTED:
                update.update(status=VerificationStatus.UNSUPPORTED, rationale="No retrieved evidence was cited.")
            audits_by_id.setdefault(audit.claim_id, audit.model_copy(update=update))

        sanitized_audits: list[ClaimAudit] = []
        for claim in drafted_claims:
            audit = audits_by_id.get(claim.claim_id)
            if audit is None:
                audit = ClaimAudit(
                    claim_id=claim.claim_id,
                    statement=claim.statement,
                    status=VerificationStatus.UNSUPPORTED,
                    rationale="The verifier omitted a verdict for this claim.",
                )
            sanitized_audits.append(audit.model_copy(update={"statement": claim.statement}))
        if not drafted_claims:
            sanitized_audits = list(audits_by_id.values())

        supported = sum(1 for a in sanitized_audits if a.status == VerificationStatus.SUPPORTED)
        partially = sum(1 for a in sanitized_audits if a.status == VerificationStatus.PARTIALLY_SUPPORTED)
        unsupported = sum(1 for a in sanitized_audits if a.status == VerificationStatus.UNSUPPORTED)
        contradicted = sum(1 for a in sanitized_audits if a.status == VerificationStatus.CONTRADICTED)

        has_unverified = (unsupported + contradicted) > 0
        should_retry = has_unverified and current_iter < max_iters

        summary = VerificationSummary(
            total_claims=len(sanitized_audits),
            supported=supported,
            partially_supported=partially,
            unsupported=unsupported,
            contradicted=contradicted,
            needs_re_retrieval=should_retry,
        )

        trace = [*state.get("node_trace", []), "verifier"]
        logger.info(
            "[Verifier] Summary: total=%d, Supported=%d, Partial=%d, Unsupported=%d, Contradicted=%d | retry=%s",
            summary.total_claims,
            supported,
            partially,
            unsupported,
            contradicted,
            should_retry,
        )

        if should_retry:
            followup_queries = [q.strip() for q in verifier_out.followup_queries if q.strip()]
            if not followup_queries:
                followup_queries = [
                    a.suggested_followup_query.strip()
                    if a.suggested_followup_query
                    else a.statement[:180]
                    for a in sanitized_audits
                    if a.status in (VerificationStatus.UNSUPPORTED, VerificationStatus.CONTRADICTED)
                ]
            followup_queries = list(dict.fromkeys(followup_queries))[:4] or [query]

            return {
                "claim_audits": sanitized_audits,
                "verification_summary": summary,
                "should_retry": True,
                "iteration_count": current_iter + 1,
                "pending_queries": followup_queries,
                "node_trace": trace,
            }

        final_markdown = _annotate_unverified_claims(draft_report, sanitized_audits)
        final_report = FinalResearchReport(
            query=query,
            report_markdown=final_markdown,
            claims=sanitized_audits,
            verification_summary=summary,
            iterations_executed=current_iter,
            retrieved_chunk_ids=[res.chunk.chunk_id for res in retrieved_results],
            citations=build_citation_entries(retrieved_results),
        )
        return {
            "claim_audits": sanitized_audits,
            "verification_summary": summary,
            "should_retry": False,
            "final_report": final_report,
            "node_trace": trace,
        }

    return verifier_node

