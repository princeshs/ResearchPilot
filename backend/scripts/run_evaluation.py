"""Controlled E1-E4 + QASPER + Verifier Macro-F1 evaluation benchmark runner."""

from __future__ import annotations

import argparse
import hashlib
import html
import re
import sqlite3
import json
import logging
import sys
import time
from collections import defaultdict
from collections.abc import Callable, Sequence
from contextlib import ExitStack
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.config import get_settings
from backend.app.evaluation.metrics import (
    bootstrap_ci,
    evaluate_verifier,
    median_latency,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    score_generation_heuristic,
    score_generation_llm,
)
from backend.app.evaluation.schemas import (
    ArmBenchmarkResult,
    BenchmarkReport,
    EvalQuestion,
    JudgeScores,
    QuestionEvalRecord,
    TargetCheckResult,
    VerifierBenchmarkResult,
    VerifierPair,
)
from backend.app.graph.state import create_initial_state
from backend.app.graph.workflow import build_research_graph
from backend.app.llm import GeminiClient
from backend.app.rag.prompts import build_citation_entries
from backend.app.rag.retrieval import HybridRetriever, _deterministic_point_id
from backend.app.rag.scientific_graph import ScientificGraph
from backend.app.rag.single_call import SingleCallResearchRunner
from backend.app.schemas import (
    ClaimAudit,
    DraftedClaim,
    PlannerOutput,
    RetrievalMode,
    RetrievalResult,
    SingleCallReport,
    SubtaskQuery,
    VerificationStatus,
    VerifierOutput,
    WriterOutput,
)

logger = logging.getLogger("run_evaluation")

ARM_SPECS: dict[str, tuple[RetrievalMode, str]] = {
    "E1": (RetrievalMode.VECTOR_ONLY, "single_call"),
    "E2": (RetrievalMode.HYBRID, "single_call"),
    "E3": (RetrievalMode.HYBRID_RERANK, "single_call"),
    "E4": (RetrievalMode.HYBRID_RERANK, "langgraph_4node"),
    "E5": (RetrievalMode.HYBRID_RERANK, "langgraph_4node"),
}


class _DryRunStubLLM(GeminiClient):
    """Deterministic stub LLM for `--dry-run` pipeline verification without Gemini calls."""

    def __init__(self) -> None:
        super().__init__(api_key="dry-run-stub")

    def generate_structured(self, *, response_schema: Any, user_prompt: str = "", **kwargs: Any) -> Any:
        if response_schema is PlannerOutput:
            q_line = user_prompt.split("\n\n", 1)[-1].strip()
            return PlannerOutput(
                subtasks=[
                    SubtaskQuery(
                        subtask_id="S1",
                        rationale="Dry-run primary query",
                        search_query=q_line,
                    )
                ]
            )
        if response_schema is WriterOutput:
            return WriterOutput(
                report_markdown=(
                    "Synthesized comparison grounded on retrieved scientific passages [dry-run]."
                ),
                claims=[
                    DraftedClaim(
                        claim_id="C1",
                        statement="Synthesized comparison grounded on retrieved scientific passages.",
                        cited_chunk_ids=[],
                    )
                ],
            )
        if response_schema is VerifierOutput:
            source = re.search(r'<source_chunk id="([^"]+)"', user_prompt)
            return VerifierOutput(
                audits=[
                    ClaimAudit(
                        claim_id="C1",
                        statement="Synthesized comparison grounded on retrieved scientific passages.",
                        status=VerificationStatus.SUPPORTED if source else VerificationStatus.UNSUPPORTED,
                        evidence_chunk_ids=[html.unescape(source[1])] if source else [],
                        rationale="Dry-run stub verification.",
                    )
                ],
                followup_queries=[],
                needs_re_retrieval=False,
            )
        raise AssertionError(f"Unexpected schema in dry-run stub: {response_schema}")

    def generate_text(self, **kwargs: Any) -> str:
        return "Dry-run baseline synthesis based on retrieved chunks."


def _load_questions(path: Path, limit: int | None = None) -> list[EvalQuestion]:
    items = [
        EvalQuestion.model_validate(item)
        for item in json.loads(path.read_text(encoding="utf-8"))
    ]
    if len({item.question_id for item in items}) != len(items):
        raise ValueError(f"Duplicate question_id in {path}")
    if limit is not None and limit > 0:
        return items[:limit]
    return items


def _load_verifier_pairs(path: Path, limit: int | None = None) -> list[VerifierPair]:
    items = [
        VerifierPair.model_validate(item)
        for item in json.loads(path.read_text(encoding="utf-8"))
    ]
    if len({pair.pair_id for pair in items}) != len(items):
        raise ValueError(f"Duplicate pair_id in {path}")
    if limit is None or limit <= 0 or limit >= len(items):
        return items

    # Stratified sampling across the 4 VerificationStatus buckets so small smoke limits cover all 4 classes.
    by_label: dict[VerificationStatus, list[VerifierPair]] = defaultdict(list)
    for pair in items:
        by_label[pair.gold_label].append(pair)

    selected: list[VerifierPair] = []
    buckets = list(by_label.values())
    idx = 0
    while len(selected) < limit and any(idx < len(b) for b in buckets):
        for bucket in buckets:
            if idx < len(bucket) and len(selected) < limit:
                selected.append(bucket[idx])
        idx += 1
    return selected


def _run_dry_single_call(
    retriever: HybridRetriever,
    query: str,
    mode: RetrievalMode,
    writer_model: str,
    top_k: int = 5,
    paper_ids: list[str] | None = None,
) -> SingleCallReport:
    results = retriever.search(
        query=query,
        top_k=top_k,
        mode=mode,
        candidate_k=25,
        paper_ids=paper_ids,
        enforce_threshold=(mode == RetrievalMode.HYBRID_RERANK),
    )
    if not results:
        answer = "Abstained cleanly: no chunks met confidence threshold. [Unsupported]"
    else:
        cites = ", ".join(f"[{r.chunk.chunk_id} | {r.chunk.title}, p.{r.chunk.page_number}]" for r in results[:2])
        snippet = " ".join(results[0].chunk.text.split()[:35])
        answer = f"{snippet} {cites}"
    return SingleCallReport(
        query=query,
        mode=mode,
        model=f"{writer_model} (dry-run)",
        report_markdown=answer,
        retrieved_results=results,
        citations=build_citation_entries(results),
    )


def _abstention_question(question: EvalQuestion) -> bool:
    return question.question_type == "abstention" or question.gold_answer.upper().startswith("ABSTAIN:")


def _validate_live_labels(retriever, questions, pairs) -> None:
    for question in questions:
        if _abstention_question(question):
            if question.gold_chunk_ids or question.gold_paper_ids:
                raise ValueError(f"Abstention case {question.question_id} has gold evidence")
        elif question.needs_chunk_verification or not question.gold_chunk_ids:
            raise ValueError(f"Human-reviewed gold chunks are required for {question.question_id}")

    signatures = set()
    for pair in pairs:
        signature = (pair.claim.strip().casefold(), pair.chunk_id)
        if pair.needs_human_review or not pair.chunk_id or signature in signatures:
            raise ValueError(f"Human-reviewed, distinct claim/evidence required for {pair.pair_id}")
        signatures.add(signature)
    if pairs and {pair.gold_label for pair in pairs} != set(VerificationStatus):
        raise ValueError("Verifier data must cover all four statuses")

    ids = {cid for question in questions for cid in question.gold_chunk_ids}
    ids.update(pair.chunk_id for pair in pairs)
    lookup = {}
    ids = sorted(ids)
    for start in range(0, len(ids), 256):
        points = retriever.client.retrieve(
            retriever.collection_name,
            [_deterministic_point_id(cid) for cid in ids[start:start + 256]],
            with_payload=True,
        )
        lookup.update({point.payload["chunk_id"]: point.payload for point in points if point.payload})
    for question in questions:
        if not _abstention_question(question):
            if any(cid not in lookup for cid in question.gold_chunk_ids):
                raise ValueError(f"Unknown gold chunk for {question.question_id}")
            found = {lookup[cid]["paper_id"] for cid in question.gold_chunk_ids}
            if found != set(question.gold_paper_ids):
                raise ValueError(f"Gold chunks must cover the required papers for {question.question_id}")
    for pair in pairs:
        source = lookup.get(pair.chunk_id)
        if (
            not source
            or source["paper_id"] != pair.paper_id
            or " ".join(pair.passage.split()) not in " ".join(source["text"].split())
        ):
            raise ValueError(f"Verifier passage does not match {pair.chunk_id} for {pair.pair_id}")


def _paired_deltas(arms, n_resamples):
    deltas = {}
    for left, right, metric in (
        ("E3", "E1", "recall_at_5"),
        ("E4", "E3", "faithfulness"),
        ("E4", "E3", "citation_precision"),
        ("E5", "E4", "recall_at_5"),
    ):
        if left not in arms or right not in arms:
            continue
        baseline = {row.question_id: row for row in arms[right].per_question}
        diffs = [
            getattr(row, metric) - getattr(baseline[row.question_id], metric)
            for row in arms[left].per_question
            if row.question_id in baseline and not row.expected_abstention
        ]
        if diffs:
            deltas[f"{left}-{right} {metric}"] = bootstrap_ci(diffs, n_resamples=n_resamples)
    return deltas


def _evaluate_arm(
    arm_name: str,
    questions: Sequence[EvalQuestion],
    retriever: HybridRetriever,
    llm_client: GeminiClient,
    writer_model: str,
    judge_model: str,
    judge_mode: str,
    dry_run: bool,
    bootstrap_resamples: int,
    checkpoint: sqlite3.Connection,
    checkpoint_prefix: str,
    graph_candidates: Callable[[str, Sequence[str]], list[str]] | None = None,
) -> ArmBenchmarkResult:
    mode, orchestration = ARM_SPECS[arm_name]
    runner = SingleCallResearchRunner(
        retriever=retriever,
        llm_client=llm_client,
        model_name=writer_model,
    )
    graph = (
        build_research_graph(
            retriever=retriever,
            llm_client=llm_client,
            writer_model=writer_model,
            allow_arxiv_ingestion=False,
            max_context_chunks=5,
            graph_candidates=graph_candidates if arm_name == "E5" else None,
        )
        if orchestration == "langgraph_4node"
        else None
    )

    records: list[QuestionEvalRecord] = []
    for q in questions:
        checkpoint_key = f"{checkpoint_prefix}/{arm_name}/{q.question_id}"
        cached = checkpoint.execute("SELECT payload FROM benchmark_records WHERE id = ?", (checkpoint_key,)).fetchone()
        if cached:
            records.append(QuestionEvalRecord.model_validate_json(cached[0]))
            continue
        with checkpoint:
            checkpoint.execute(
                "INSERT OR REPLACE INTO benchmark_failures (id, detail) VALUES (?, ?)",
                (checkpoint_key, "Interrupted before the record was committed"),
            )
        try:
            logger.info("Evaluating %s %s", arm_name, q.question_id)
            t0 = time.perf_counter()
            paper_scope = q.gold_paper_ids if q.question_type == "single_paper" else None
            if orchestration == "single_call":
                if dry_run:
                    res_obj = _run_dry_single_call(
                        retriever, q.question, mode, writer_model, top_k=5, paper_ids=paper_scope,
                    )
                else:
                    res_obj = runner.run(
                        query=q.question, mode=mode, top_k=5, candidate_k=25, paper_ids=paper_scope,
                    )
                retrieved_results: list[RetrievalResult] = res_obj.retrieved_results
                answer_md = res_obj.report_markdown
            else:
                assert graph is not None
                state_out = graph.invoke(
                    create_initial_state(
                        query=q.question,
                        retrieval_mode=mode,
                        top_k_per_query=5,
                        max_iterations=2,
                        paper_scope=paper_scope,
                    )
                )
                retrieved_results = list(state_out.get("retrieved_results", []))
                final_report = state_out.get("final_report")
                answer_md = final_report.report_markdown if final_report else state_out.get("draft_report", "")

            latency = time.perf_counter() - t0
            retrieved_chunk_ids = [r.chunk.chunk_id for r in retrieved_results]
            retrieved_paper_ids = [r.chunk.paper_id for r in retrieved_results]

            expected_abstention = _abstention_question(q)
            if expected_abstention:
                gold_granularity = "abstention"
                r5 = p5 = mrr_val = 0.0
            elif q.gold_chunk_ids:
                gold_granularity = "chunk_id"
                r5 = recall_at_k(retrieved_chunk_ids, q.gold_chunk_ids, k=5)
                p5 = precision_at_k(retrieved_chunk_ids, q.gold_chunk_ids, k=5)
                mrr_val = reciprocal_rank(retrieved_chunk_ids, q.gold_chunk_ids)
            else:
                gold_granularity = "paper_id"
                r5 = recall_at_k(retrieved_paper_ids, q.gold_paper_ids, k=5)
                p5 = precision_at_k(retrieved_paper_ids, q.gold_paper_ids, k=5)
                mrr_val = reciprocal_rank(retrieved_paper_ids, q.gold_paper_ids)

            if expected_abstention:
                j_scores = JudgeScores(faithfulness=0, answer_relevancy=0, citation_precision=0)
            elif dry_run or judge_mode == "heuristic":
                j_scores = score_generation_heuristic(q.question, q.gold_answer, answer_md, retrieved_results)
            else:
                j_scores = score_generation_llm(
                    llm_client=llm_client,
                    question=q.question,
                    gold_answer=q.gold_answer,
                    answer_markdown=answer_md,
                    retrieved_results=retrieved_results,
                    judge_model=judge_model,
                )

            record = QuestionEvalRecord(
                question_id=q.question_id,
                question=q.question,
                gold_granularity=gold_granularity,
                retrieved_chunk_ids=retrieved_chunk_ids,
                retrieved_paper_ids=retrieved_paper_ids,
                recall_at_5=round(r5, 4),
                precision_at_5=round(p5, 4),
                mrr=round(mrr_val, 4),
                latency_sec=round(latency, 3),
                faithfulness=j_scores.faithfulness,
                answer_relevancy=j_scores.answer_relevancy,
                citation_precision=j_scores.citation_precision,
                abstained=not retrieved_results or answer_md.lstrip().startswith("[Abstained]"),
                answer_preview=answer_md[:240],
                answer_markdown=answer_md,
                expected_abstention=expected_abstention,
                question_type=q.question_type,
            )
            records.append(record)
            with checkpoint:
                checkpoint.execute(
                    "INSERT INTO benchmark_records (id, payload) VALUES (?, ?)",
                    (checkpoint_key, record.model_dump_json()),
                )
                checkpoint.execute("DELETE FROM benchmark_failures WHERE id = ?", (checkpoint_key,))
        except Exception as exc:
            with checkpoint:
                checkpoint.execute(
                    "UPDATE benchmark_failures SET detail = ? WHERE id = ?",
                    (type(exc).__name__, checkpoint_key),
                )
            logger.error("Stopped on %s %s (%s). Completed records are saved.",
                         arm_name, q.question_id, type(exc).__name__)
            raise

    answerable = [row for row in records if not row.expected_abstention]

    return ArmBenchmarkResult(
        arm_name=arm_name,
        retrieval_mode=mode.value,
        orchestration=orchestration,
        writer_model=f"{writer_model} (dry-run)" if dry_run else writer_model,
        judge_model="heuristic-dry-run" if (dry_run or judge_mode == "heuristic") else judge_model,
        num_questions=len(records),
        recall_at_5=bootstrap_ci([r.recall_at_5 for r in answerable], n_resamples=bootstrap_resamples),
        precision_at_5=bootstrap_ci([r.precision_at_5 for r in answerable], n_resamples=bootstrap_resamples),
        mrr=bootstrap_ci([r.mrr for r in answerable], n_resamples=bootstrap_resamples),
        faithfulness=bootstrap_ci([r.faithfulness for r in answerable], n_resamples=bootstrap_resamples),
        answer_relevancy=bootstrap_ci([r.answer_relevancy for r in answerable], n_resamples=bootstrap_resamples),
        citation_precision=bootstrap_ci([r.citation_precision for r in answerable], n_resamples=bootstrap_resamples),
        median_latency_sec=round(median_latency([r.latency_sec for r in records]), 3),
        latency_ci=bootstrap_ci(
            [r.latency_sec for r in records], n_resamples=bootstrap_resamples, statistic=median_latency,
        ),
        abstention_count=sum(r.expected_abstention for r in records),
        correct_abstentions=sum(r.expected_abstention and r.abstained for r in records),
        per_question=records,
    )


def _compute_target_checks(
    arms: dict[str, ArmBenchmarkResult],
    verifier_result: VerifierBenchmarkResult | None,
) -> list[TargetCheckResult]:
    checks: list[TargetCheckResult] = []

    if "E3" in arms and "E1" in arms:
        lift = arms["E3"].recall_at_5.mean - arms["E1"].recall_at_5.mean
        checks.append(
            TargetCheckResult(
                name="Hybrid + Rerank Recall@5 Lift",
                target_description="E3 improves Recall@5 by >= +0.10 (+10 pp) over E1",
                observed_value=f"{lift:+.4f} ({arms['E1'].recall_at_5.mean:.4f} -> {arms['E3'].recall_at_5.mean:.4f})",
                passed=lift >= 0.10,
            )
        )
    else:
        checks.append(
            TargetCheckResult(
                name="Hybrid + Rerank Recall@5 Lift",
                target_description="E3 improves Recall@5 by >= +0.10 (+10 pp) over E1",
                observed_value="Skipped (requires E1 and E3)",
                passed=None,
            )
        )

    if "E4" in arms:
        faith = arms["E4"].faithfulness.mean
        checks.append(
            TargetCheckResult(
                name="Multi-Agent Faithfulness",
                target_description="E4 achieves Faithfulness >= 0.85",
                observed_value=f"{faith:.4f} [95% CI: {arms['E4'].faithfulness.ci_low:.4f}, {arms['E4'].faithfulness.ci_high:.4f}]",
                passed=faith >= 0.85,
            )
        )
    if "E4" in arms and "E3" in arms:
        f_lift = arms["E4"].faithfulness.mean - arms["E3"].faithfulness.mean
        c_lift = arms["E4"].citation_precision.mean - arms["E3"].citation_precision.mean
        checks.append(
            TargetCheckResult(
                name="Multi-Agent Lift vs Single-Call E3",
                target_description="E4 beats E3 by >= +0.05 on Faithfulness and Citation Precision",
                observed_value=f"Faithfulness {f_lift:+.4f}, Citation Precision {c_lift:+.4f}",
                passed=(f_lift >= 0.05 and c_lift >= 0.05),
            )
        )

    if verifier_result is not None:
        mf1 = verifier_result.macro_f1
        checks.append(
            TargetCheckResult(
                name="Verifier Reliability (Macro-F1)",
                target_description="Verifier Macro-F1 >= 0.80 across 4 statuses",
                observed_value=f"{mf1:.4f} (n={verifier_result.num_pairs})",
                passed=mf1 >= 0.80,
            )
        )

    return checks


def _render_markdown_report(report: BenchmarkReport) -> str:
    lines: list[str] = [
        "# ResearchPilot Controlled Benchmark Report (Ablations and Verifier)",
        "",
        f"- **Dataset**: `{report.dataset_path}`",
        f"- **Qdrant Collection**: `{report.qdrant_collection}`",
        f"- **Fixed Generator**: `{report.writer_model}`",
        f"- **Judge Model**: `{report.judge_model}`",
        f"- **Protocol**: `{report.protocol_id}`",
        f"- **Dry run**: `{report.dry_run}`",
        f"- **Thinking setting / evidence budget**: `{report.writer_thinking_level}` / {report.evidence_budget} chunks",
        f"- **Bootstrap Resamples**: `{report.bootstrap_resamples}` (95% CI)",
        "",
        "## 1. Multi-Paper Benchmark",
        "",
        "| Arm | Mode / Orchestration | N | Recall@5 (95% CI) | Precision@5 (95% CI) | MRR (95% CI) | Faithfulness (95% CI) | Answer Relevancy (95% CI) | Citation Precision (95% CI) | Median Latency |",
        "|---|---|---:|---|---|---|---|---|---|---:|",
    ]

    def _fmt(m: Any) -> str:
        return f"{m.mean:.3f} [{m.ci_low:.3f}, {m.ci_high:.3f}]"

    for name in ARM_SPECS:
        if name not in report.arms:
            continue
        arm = report.arms[name]
        lines.append(
            f"| **{arm.arm_name}** | `{arm.retrieval_mode}` / `{arm.orchestration}` | {arm.num_questions} | "
            f"{_fmt(arm.recall_at_5)} | {_fmt(arm.precision_at_5)} | {_fmt(arm.mrr)} | "
            f"{_fmt(arm.faithfulness)} | {_fmt(arm.answer_relevancy)} | {_fmt(arm.citation_precision)} | "
            f"{_fmt(arm.latency_ci) if arm.latency_ci else arm.median_latency_sec}s |"
        )

    lines.extend([
        "", "## Paired differences",
        "", "| Comparison | Estimate and 95% CI |", "|---|---|",
    ])
    lines.extend(f"| {name} | {_fmt(metric)} |" for name, metric in report.paired_deltas.items())
    lines.extend([
        "", "## Abstention cases",
        "", "| Arm | Withheld answer | Annotated abstention cases |", "|---|---:|---:|",
    ])
    lines.extend(
        f"| {arm.arm_name} | {arm.correct_abstentions} | {arm.abstention_count} |"
        for arm in report.arms.values()
    )

    if report.qasper_arms:
        lines.extend(
            [
                "",
                "## 2. Single-Paper Grounding",
                "",
                "| Arm | N | Recall@5 | MRR | Faithfulness | Citation Precision | Median Latency |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for name, arm in report.qasper_arms.items():
            lines.append(
                f"| **{name}** | {arm.num_questions} | {arm.recall_at_5.mean:.3f} | {arm.mrr.mean:.3f} | "
                f"{arm.faithfulness.mean:.3f} | {arm.citation_precision.mean:.3f} | {arm.median_latency_sec:.2f}s |"
            )

    if report.verifier_benchmark is not None:
        vb = report.verifier_benchmark
        lines.extend(
            [
                "",
                "## 3. Post-Draft Verifier Reliability",
                "",
                f"- **Verifier Model**: `{vb.model}`",
                f"- **Pairs Evaluated**: `{vb.num_pairs}`",
                f"- **Macro-F1**: `{vb.macro_f1:.4f}` | **Accuracy**: `{vb.accuracy:.4f}`",
                "",
                "### Per-Class Metrics",
                "| Status | Precision | Recall | F1 | Support |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for cls_m in vb.per_class:
            lines.append(
                f"| {cls_m.label.value} | {cls_m.precision:.4f} | {cls_m.recall:.4f} | "
                f"{cls_m.f1:.4f} | {cls_m.support} |"
            )
        if vb.macro_f1_ci:
            lines.extend(["", f"Macro-F1 95% interval {_fmt(vb.macro_f1_ci)}"])

        lines.extend(
            [
                "",
                "### 4x4 Confusion Matrix (Rows = Gold, Cols = Predicted)",
                "| Gold \\ Pred | Supported | Partially Supported | Unsupported | Contradicted |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for label, row in zip(vb.labels_order, vb.confusion_matrix):
            lines.append(f"| **{label.value}** | {row[0]} | {row[1]} | {row[2]} | {row[3]} |")

    if report.dry_run:
        lines.extend([
            "", "This dry run uses stub answers and heuristic judging. Retrieval may use paper-level labels "
            "when reviewed chunk IDs are absent. The dry run checks benchmark execution.",
        ])
    lines.extend(
        [
            "",
            "## 4. Pre-Registered Target Checks",
            "",
            "| Criterion | Target | Observed | Status |",
            "|---|---|---|---|",
        ]
    )
    if not report.target_checks:
        lines.append("| Controlled targets | — | — | Not scored for this run |")
    for chk in report.target_checks:
        badge = "PASS" if chk.passed is True else ("FAIL" if chk.passed is False else "SKIPPED")
        lines.append(f"| {chk.name} | {chk.target_description} | {chk.observed_value} | **{badge}** |")

    return "\n".join(lines) + "\n"


def run_benchmark(
    test_file: Path | None = None,
    qasper_file: Path | None = None,
    qasper_qdrant_path: Path | None = None,
    verifier_file: Path | None = None,
    arms: Sequence[str] = ("E1", "E2", "E3", "E4"),
    limit: int | None = None,
    include_qasper: bool = False,
    skip_verifier: bool = False,
    writer_model: str | None = None,
    judge_model: str | None = None,
    judge_mode: str = "llm",
    dry_run: bool = False,
    bootstrap_resamples: int = 1000,
    qdrant_path: Path | None = None,
    collection_name: str | None = None,
    output_dir: Path | None = None,
) -> BenchmarkReport:
    settings = get_settings()
    if bootstrap_resamples < 1:
        raise ValueError("At least one bootstrap resample is required")
    if limit is not None and limit < 1:
        raise ValueError("The question limit must be positive")
    resolved_test = Path(test_file or (settings.eval_dir / "test_questions.json"))
    resolved_qasper = Path(qasper_file or (settings.eval_dir / "qasper_sample.json"))
    resolved_verifier = Path(verifier_file or (settings.eval_dir / "verifier_pairs.json"))
    resolved_out_dir = Path(output_dir or settings.results_dir)
    resolved_out_dir.mkdir(parents=True, exist_ok=True)

    active_writer = writer_model or settings.writer_model
    active_judge = judge_model or settings.planner_verifier_model
    active_judge_mode = "heuristic" if dry_run else judge_mode

    llm_client: GeminiClient = _DryRunStubLLM() if dry_run else GeminiClient()
    if not dry_run and not llm_client.is_configured:
        raise RuntimeError(
            "GEMINI_API_KEY is not set in `.env`. Configure GEMINI_API_KEY or pass `--dry-run` "
            "to test deterministic retrieval, metrics, bootstrap CIs, and Macro-F1 offline."
        )

    questions = _load_questions(resolved_test, limit=limit)
    single_paper = _load_questions(resolved_qasper, limit=limit) if include_qasper else []
    if include_qasper and not dry_run and (
        not qasper_qdrant_path or not single_paper or any(not q.source or not q.source_sha256 for q in single_paper)
    ):
        raise ValueError("Supply reviewed official QASPER questions and their separate --qasper-qdrant-path")
    pairs = _load_verifier_pairs(
        resolved_verifier, limit=(limit * 4 if limit is not None else None),
    ) if not skip_verifier else []
    protocol = hashlib.sha256(json.dumps({
        "version": 4,
        "questions": [q.model_dump() for q in questions + single_paper],
        "pairs": [pair.model_dump() for pair in pairs],
        "writer": active_writer, "thinking": settings.writer_thinking_level,
        "judge": active_judge, "judge_mode": active_judge_mode, "dry_run": dry_run,
        "planner_verifier": settings.planner_verifier_model,
        "retrieval": [settings.dense_model_name, settings.sparse_model_name,
                      settings.reranker_model_name, settings.reranker_min_score],
        "neo4j": [settings.neo4j_uri, settings.neo4j_database] if "E5" in arms else None,
    }, sort_keys=True).encode())
    assert questions, f"No evaluation questions found in {resolved_test}"

    arm_results: dict[str, ArmBenchmarkResult] = {}
    qasper_results: dict[str, ArmBenchmarkResult] = {}

    with ExitStack() as stack:
        retriever = stack.enter_context(HybridRetriever(
            qdrant_path=qdrant_path,
            qdrant_url="" if qdrant_path is not None else None,
            collection_name=collection_name,
        ))
        checkpoint = sqlite3.connect(resolved_out_dir / "benchmark_checkpoint.sqlite3")
        stack.callback(checkpoint.close)
        checkpoint.execute("CREATE TABLE IF NOT EXISTS benchmark_records (id TEXT PRIMARY KEY, payload TEXT NOT NULL)")
        checkpoint.execute("CREATE TABLE IF NOT EXISTS benchmark_failures (id TEXT PRIMARY KEY, detail TEXT NOT NULL)")
        graph_candidates = None
        if "E5" in arms:
            if not settings.neo4j_uri or not settings.neo4j_password:
                raise ValueError("E5 requires NEO4J_URI and NEO4J_PASSWORD")
            scientific_graph = stack.enter_context(ScientificGraph(
                settings.neo4j_uri, settings.neo4j_user, settings.neo4j_password, settings.neo4j_database,
            ))
            graph_candidates = scientific_graph.candidate_chunk_ids
            facts = scientific_graph.query(
                "MATCH (p:Paper)-[r:PROPOSES|EVALUATED_ON|REPORTS_METRIC]->(e) "
                "RETURN p.id AS paper, type(r) AS relation, r.chunk_id AS chunk, e.id AS entity, "
                "e.aliases AS aliases ORDER BY paper, relation, chunk, entity"
            )
            if not facts:
                raise ValueError("E5 requires source-grounded scientific relationships in Neo4j")
            protocol.update(json.dumps([dict(row) for row in facts], sort_keys=True).encode())
            graph_links = scientific_graph.query(
                "MATCH (p:Paper)-[:CITES]->(q:Paper) RETURN p.id AS source, q.id AS target ORDER BY source, target"
            )
            protocol.update(json.dumps([dict(row) for row in graph_links], sort_keys=True).encode())
        offset = None
        while True:
            points, offset = retriever.client.scroll(retriever.collection_name, limit=256, offset=offset)
            for point in points:
                protocol.update(json.dumps(point.payload, sort_keys=True).encode())
            if offset is None:
                break
        single_retriever = retriever
        if single_paper and qasper_qdrant_path is not None:
            single_retriever = stack.enter_context(HybridRetriever(
                qdrant_path=qasper_qdrant_path, qdrant_url="", collection_name=collection_name,
            ))
            single_offset = None
            while True:
                points, single_offset = single_retriever.client.scroll(
                    single_retriever.collection_name, limit=256, offset=single_offset,
                )
                for point in points:
                    protocol.update(json.dumps(point.payload, sort_keys=True).encode())
                if single_offset is None:
                    break
        protocol_id = protocol.hexdigest()
        if not dry_run:
            _validate_live_labels(retriever, questions, pairs)
            _validate_live_labels(single_retriever, single_paper, [])
        if retriever.count_chunks() == 0:
            raise RuntimeError(
                f"Qdrant collection '{retriever.collection_name}' is empty. Index papers first."
            )

        for arm_name in arms:
            if arm_name not in ARM_SPECS:
                raise ValueError(f"Unknown arm '{arm_name}'. Expected one of {list(ARM_SPECS)}.")
            print(f"Running {arm_name} on {len(questions)} question(s) (dry_run={dry_run})...")
            arm_results[arm_name] = _evaluate_arm(
                arm_name=arm_name,
                questions=questions,
                retriever=retriever,
                llm_client=llm_client,
                writer_model=active_writer,
                judge_model=active_judge,
                judge_mode=active_judge_mode,
                dry_run=dry_run,
                bootstrap_resamples=bootstrap_resamples,
                checkpoint=checkpoint,
                checkpoint_prefix=f"{protocol_id}/test",
                graph_candidates=graph_candidates,
            )

        if single_paper:
            for arm_name in (name for name in arms if name != "E5"):
                qasper_results[arm_name] = _evaluate_arm(
                    arm_name=arm_name,
                    questions=single_paper,
                    retriever=single_retriever,
                    llm_client=llm_client,
                    writer_model=active_writer,
                    judge_model=active_judge,
                    judge_mode=active_judge_mode,
                    dry_run=dry_run,
                    bootstrap_resamples=bootstrap_resamples,
                    checkpoint=checkpoint,
                    checkpoint_prefix=f"{protocol_id}/single-paper",
                    graph_candidates=graph_candidates,
                )

        resolved_collection = retriever.collection_name
        verifier_result: VerifierBenchmarkResult | None = None
        if pairs:
            def load_prediction(pair_id: str) -> str | None:
                row = checkpoint.execute(
                    "SELECT payload FROM benchmark_records WHERE id = ?",
                    (f"{protocol_id}/verifier/{pair_id}",),
                ).fetchone()
                return row[0] if row else None

            def save_prediction(pair_id: str, value: str) -> None:
                with checkpoint:
                    checkpoint.execute(
                        "INSERT INTO benchmark_records (id, payload) VALUES (?, ?)",
                        (f"{protocol_id}/verifier/{pair_id}", value),
                    )

            print(f"Evaluating Verifier on {len(pairs)} pair(s) (dry_run={dry_run})...")
            verifier_result = evaluate_verifier(
                pairs=pairs,
                llm_client=llm_client,
                verifier_model=settings.planner_verifier_model,
                dry_run=dry_run,
                load_prediction=load_prediction,
                save_prediction=save_prediction,
                bootstrap_resamples=bootstrap_resamples,
            )

    controlled_run = not dry_run and limit is None and active_judge_mode == "llm"
    target_checks = _compute_target_checks(arm_results, verifier_result) if controlled_run else []
    deltas = _paired_deltas(arm_results, bootstrap_resamples)
    if "E5-E4 recall_at_5" in deltas and controlled_run:
        lift = deltas["E5-E4 recall_at_5"].mean
        latency = arm_results["E5"].median_latency_sec
        target_checks.append(TargetCheckResult(
            name="GraphRAG cross-paper lift and latency",
            target_description="E5 improves Recall@5 by at least 0.05 with median latency below 90 seconds",
            observed_value=f"Recall@5 {lift:+.4f}, median latency {latency:.3f}s",
            passed=lift >= 0.05 and latency < 90.0,
        ))
    report = BenchmarkReport(
        dataset_path=str(resolved_test),
        qdrant_collection=resolved_collection,
        writer_model=f"{active_writer} (dry-run)" if dry_run else active_writer,
        judge_model="heuristic-dry-run" if active_judge_mode == "heuristic" else active_judge,
        bootstrap_resamples=bootstrap_resamples,
        arms=arm_results,
        qasper_arms=qasper_results,
        verifier_benchmark=verifier_result,
        target_checks=target_checks,
        paired_deltas=deltas,
        protocol_id=protocol_id,
        dry_run=dry_run,
        writer_thinking_level=settings.writer_thinking_level,
    )

    basename = "benchmark_dry_run" if dry_run else ("e1_e5_benchmark" if "E5" in arms else "e1_e4_benchmark")
    json_path = resolved_out_dir / f"{basename}.json"
    md_path = resolved_out_dir / f"{basename}.md"
    json_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    md_content = _render_markdown_report(report)
    md_path.write_text(md_content, encoding="utf-8")

    print(f"\nSaved JSON benchmark -> {json_path}")
    print(f"Saved Markdown report -> {md_path}\n")
    print(md_content)
    return report


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    )
    parser = argparse.ArgumentParser(description="Run ResearchPilot E1-E4 & Verifier benchmark.")
    parser.add_argument("--test-file", type=Path, default=None, help="Path to multi-paper test questions JSON.")
    parser.add_argument("--qasper-qdrant-path", type=Path, help="Dedicated QASPER Qdrant directory.")
    parser.add_argument("--qasper-file", type=Path, default=None, help="Path to QASPER sample JSON.")
    parser.add_argument("--verifier-file", type=Path, default=None, help="Path to verifier claim-passage pairs JSON.")
    parser.add_argument("--arms", nargs="+", default=["E1", "E2", "E3", "E4"], help="Ablation arms to run.")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of questions (and stratified verifier pairs).")
    parser.add_argument("--include-qasper", action="store_true", help="Also run QASPER single-paper grounding check.")
    parser.add_argument("--skip-verifier", action="store_true", help="Skip Verifier Macro-F1 evaluation.")
    parser.add_argument("--writer-model", default=None, help="Fixed generator model across E1-E4 (default Settings.writer_model).")
    parser.add_argument("--judge-model", default=None, help="LLM-as-judge model (default Settings.planner_verifier_model).")
    parser.add_argument("--judge-mode", choices=["llm", "heuristic"], default="llm", help="Use LLM judge or heuristic scoring.")
    parser.add_argument("--dry-run", action="store_true", help="Run real Qdrant retrieval + metrics/CIs/Macro-F1 without Gemini calls.")
    parser.add_argument("--bootstrap-resamples", type=int, default=1000, help="Bootstrap resamples for 95%% CIs.")
    parser.add_argument("--qdrant-path", type=Path, default=None, help="Override local Qdrant path.")
    parser.add_argument("--collection", default=None, help="Override Qdrant collection name.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Override results output directory.")
    args = parser.parse_args()

    run_benchmark(
        test_file=args.test_file,
        qasper_file=args.qasper_file,
        qasper_qdrant_path=args.qasper_qdrant_path,
        verifier_file=args.verifier_file,
        arms=args.arms,
        limit=args.limit,
        include_qasper=args.include_qasper,
        skip_verifier=args.skip_verifier,
        writer_model=args.writer_model,
        judge_model=args.judge_model,
        judge_mode=args.judge_mode,
        dry_run=args.dry_run,
        bootstrap_resamples=args.bootstrap_resamples,
        qdrant_path=args.qdrant_path,
        collection_name=args.collection,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()

