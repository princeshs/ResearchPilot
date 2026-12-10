"""Controlled E1-E4 + QASPER + Verifier Macro-F1 evaluation benchmark runner."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from collections import defaultdict
from collections.abc import Sequence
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
    QuestionEvalRecord,
    TargetCheckResult,
    VerifierBenchmarkResult,
    VerifierPair,
)
from backend.app.graph.state import create_initial_state
from backend.app.graph.workflow import build_research_graph
from backend.app.llm import GeminiClient
from backend.app.rag.prompts import build_citation_entries
from backend.app.rag.retrieval import HybridRetriever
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
}


class _DryRunStubLLM(GeminiClient):
    """Deterministic stub LLM for `--dry-run` pipeline verification without Gemini calls."""

    def __init__(self) -> None:
        super().__init__(api_key="dry-run-stub")

    def generate_structured(self, *, response_schema: Any, user_prompt: str = "", **kwargs: Any) -> Any:
        if response_schema is PlannerOutput:
            # Extract question line after colon if present.
            q_line = user_prompt.splitlines()[-1].strip() or "transformer diffusion attention"
            return PlannerOutput(
                subtasks=[
                    SubtaskQuery(
                        subtask_id="S1",
                        rationale="Dry-run primary query",
                        search_query=q_line[:160],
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
            return VerifierOutput(
                audits=[
                    ClaimAudit(
                        claim_id="C1",
                        statement="Synthesized comparison grounded on retrieved scientific passages.",
                        status=VerificationStatus.SUPPORTED,
                        evidence_chunk_ids=[],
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
    if limit is not None and limit > 0:
        return items[:limit]
    return items


def _load_verifier_pairs(path: Path, limit: int | None = None) -> list[VerifierPair]:
    items = [
        VerifierPair.model_validate(item)
        for item in json.loads(path.read_text(encoding="utf-8"))
    ]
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
) -> SingleCallReport:
    results = retriever.search(
        query=query,
        top_k=top_k,
        mode=mode,
        candidate_k=25,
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
        )
        if orchestration == "langgraph_4node"
        else None
    )

    records: list[QuestionEvalRecord] = []
    for q in questions:
        t0 = time.perf_counter()
        if orchestration == "single_call":
            if dry_run:
                res_obj = _run_dry_single_call(retriever, q.question, mode, writer_model, top_k=5)
            else:
                res_obj = runner.run(query=q.question, mode=mode, top_k=5, candidate_k=25)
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
                )
            )
            retrieved_results = list(state_out.get("retrieved_results", []))
            final_report = state_out.get("final_report")
            answer_md = final_report.report_markdown if final_report else state_out.get("draft_report", "")

        latency = time.perf_counter() - t0
        retrieved_chunk_ids = [r.chunk.chunk_id for r in retrieved_results]
        retrieved_paper_ids = [r.chunk.paper_id for r in retrieved_results]

        if q.gold_chunk_ids:
            gold_granularity = "chunk_id"
            r5 = recall_at_k(retrieved_chunk_ids, q.gold_chunk_ids, k=5)
            p5 = precision_at_k(retrieved_chunk_ids, q.gold_chunk_ids, k=5)
            mrr_val = reciprocal_rank(retrieved_chunk_ids, q.gold_chunk_ids)
        else:
            gold_granularity = "paper_id"
            r5 = recall_at_k(retrieved_paper_ids, q.gold_paper_ids, k=5)
            p5 = precision_at_k(retrieved_paper_ids, q.gold_paper_ids, k=5)
            mrr_val = reciprocal_rank(retrieved_paper_ids, q.gold_paper_ids)

        if dry_run or judge_mode == "heuristic":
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

        records.append(
            QuestionEvalRecord(
                question_id=q.question_id,
                question=q.question,
                gold_granularity=gold_granularity,
                retrieved_chunk_ids=retrieved_chunk_ids[:10],
                retrieved_paper_ids=retrieved_paper_ids[:10],
                recall_at_5=round(r5, 4),
                precision_at_5=round(p5, 4),
                mrr=round(mrr_val, 4),
                latency_sec=round(latency, 3),
                faithfulness=j_scores.faithfulness,
                answer_relevancy=j_scores.answer_relevancy,
                citation_precision=j_scores.citation_precision,
                abstained=(len(retrieved_results) == 0),
                answer_preview=answer_md[:240],
            )
        )

    return ArmBenchmarkResult(
        arm_name=arm_name,
        retrieval_mode=mode.value,
        orchestration=orchestration,
        writer_model=f"{writer_model} (dry-run)" if dry_run else writer_model,
        judge_model="heuristic-dry-run" if (dry_run or judge_mode == "heuristic") else judge_model,
        num_questions=len(records),
        recall_at_5=bootstrap_ci([r.recall_at_5 for r in records], n_resamples=bootstrap_resamples),
        precision_at_5=bootstrap_ci([r.precision_at_5 for r in records], n_resamples=bootstrap_resamples),
        mrr=bootstrap_ci([r.mrr for r in records], n_resamples=bootstrap_resamples),
        faithfulness=bootstrap_ci([r.faithfulness for r in records], n_resamples=bootstrap_resamples),
        answer_relevancy=bootstrap_ci([r.answer_relevancy for r in records], n_resamples=bootstrap_resamples),
        citation_precision=bootstrap_ci([r.citation_precision for r in records], n_resamples=bootstrap_resamples),
        median_latency_sec=round(median_latency([r.latency_sec for r in records]), 3),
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
        lat = arms["E4"].median_latency_sec
        checks.append(
            TargetCheckResult(
                name="End-to-End Median Latency",
                target_description="E4 median latency < 90.0s",
                observed_value=f"{lat:.3f}s",
                passed=lat < 90.0,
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
        "# ResearchPilot Controlled Benchmark Report (E1–E4 & Verifier)",
        "",
        f"- **Dataset**: `{report.dataset_path}`",
        f"- **Qdrant Collection**: `{report.qdrant_collection}`",
        f"- **Fixed Generator (E1–E4)**: `{report.writer_model}`",
        f"- **Judge Model**: `{report.judge_model}`",
        f"- **Bootstrap Resamples**: `{report.bootstrap_resamples}` (95% CI)",
        "",
        "## 1. Multi-Paper Benchmark (E1–E4)",
        "",
        "| Arm | Mode / Orchestration | N | Recall@5 (95% CI) | Precision@5 (95% CI) | MRR (95% CI) | Faithfulness (95% CI) | Answer Relevancy (95% CI) | Citation Precision (95% CI) | Median Latency |",
        "|---|---|---:|---|---|---|---|---|---|---:|",
    ]

    def _fmt(m: Any) -> str:
        return f"{m.mean:.3f} [{m.ci_low:.3f}, {m.ci_high:.3f}]"

    for name in ("E1", "E2", "E3", "E4"):
        if name not in report.arms:
            continue
        arm = report.arms[name]
        lines.append(
            f"| **{arm.arm_name}** | `{arm.retrieval_mode}` / `{arm.orchestration}` | {arm.num_questions} | "
            f"{_fmt(arm.recall_at_5)} | {_fmt(arm.precision_at_5)} | {_fmt(arm.mrr)} | "
            f"{_fmt(arm.faithfulness)} | {_fmt(arm.answer_relevancy)} | {_fmt(arm.citation_precision)} | "
            f"{arm.median_latency_sec:.2f}s |"
        )

    if report.qasper_arms:
        lines.extend(
            [
                "",
                "## 2. Single-Paper Grounding (QASPER Sample)",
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

    lines.extend(
        [
            "",
            "## 4. Pre-Registered Target Checks",
            "",
            "| Criterion | Target | Observed | Status |",
            "|---|---|---|---|",
        ]
    )
    for chk in report.target_checks:
        badge = "PASS" if chk.passed is True else ("FAIL" if chk.passed is False else "SKIPPED")
        lines.append(f"| {chk.name} | {chk.target_description} | {chk.observed_value} | **{badge}** |")

    return "\n".join(lines) + "\n"


def run_benchmark(
    test_file: Path | None = None,
    qasper_file: Path | None = None,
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
    assert questions, f"No evaluation questions found in {resolved_test}"

    arm_results: dict[str, ArmBenchmarkResult] = {}
    qasper_results: dict[str, ArmBenchmarkResult] = {}

    with HybridRetriever(qdrant_path=qdrant_path, collection_name=collection_name) as retriever:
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
            )

        if include_qasper and resolved_qasper.is_file():
            qasper_qs = _load_questions(resolved_qasper, limit=limit)
            for arm_name in arms:
                qasper_results[arm_name] = _evaluate_arm(
                    arm_name=arm_name,
                    questions=qasper_qs,
                    retriever=retriever,
                    llm_client=llm_client,
                    writer_model=active_writer,
                    judge_model=active_judge,
                    judge_mode=active_judge_mode,
                    dry_run=dry_run,
                    bootstrap_resamples=bootstrap_resamples,
                )

        resolved_collection = retriever.collection_name

    verifier_result: VerifierBenchmarkResult | None = None
    if not skip_verifier and resolved_verifier.is_file():
        pairs = _load_verifier_pairs(
            resolved_verifier,
            limit=(limit * 4 if limit is not None else None),
        )
        print(f"Evaluating Verifier on {len(pairs)} pair(s) (dry_run={dry_run})...")
        verifier_result = evaluate_verifier(
            pairs=pairs,
            llm_client=llm_client,
            verifier_model=active_judge,
            dry_run=dry_run,
        )

    target_checks = _compute_target_checks(arm_results, verifier_result)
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
    )

    json_path = resolved_out_dir / "e1_e4_benchmark.json"
    md_path = resolved_out_dir / "e1_e4_benchmark.md"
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

