"""Deterministic IR metrics, 95% bootstrap CIs, LLM-as-judge, and Verifier Macro-F1."""

from __future__ import annotations

import logging
import random
import re
import statistics
from collections.abc import Callable, Sequence

from backend.app.config import get_settings
from backend.app.evaluation.schemas import (
    BootstrapMetric,
    JudgeScores,
    VerifierBenchmarkResult,
    VerifierClassMetrics,
    VerifierPair,
)
from backend.app.llm import GeminiClient
from backend.app.rag.prompts import UNTRUSTED_DATA_SECURITY_RULE, format_source_chunks_xml
from backend.app.schemas import (
    DocumentChunk,
    RetrievalMode,
    RetrievalResult,
    VerificationStatus,
    VerifierOutput,
    DraftedClaim,
)

logger = logging.getLogger(__name__)

VERIFICATION_LABELS_ORDER: list[VerificationStatus] = [
    VerificationStatus.SUPPORTED,
    VerificationStatus.PARTIALLY_SUPPORTED,
    VerificationStatus.UNSUPPORTED,
    VerificationStatus.CONTRADICTED,
]

_INLINE_CHUNK_CITE_RE = re.compile(r"\[([A-Za-z0-9._-]+::p\d+::c\d+)\b")
_WORD_RE = re.compile(r"[a-z0-9]{3,}")

JUDGE_SYSTEM_PROMPT = f"""You are an impartial scientific evaluation judge for ResearchPilot.
Score the candidate response from 0.0 to 1.0 on three dimensions using ONLY the retrieved <source_chunk> evidence and the reference gold answer:

{UNTRUSTED_DATA_SECURITY_RULE}

SCORING RUBRIC (0.0 to 1.0):
1. `faithfulness`: Fraction of factual claims in the candidate response that are directly supported by the provided <source_chunk> passages (penalize hallucinations or ungrounded claims; clean abstention when evidence is absent scores 1.0).
2. `answer_relevancy`: How completely and accurately the candidate response answers the research question compared to the reference gold answer.
3. `citation_precision`: Fraction of inline `[chunk_id | Title, p.X]` citations in the candidate response that accurately point to a retrieved chunk supporting that sentence (0.0 if citations are fabricated or missing when making claims)."""

VERIFIER_PAIR_SYSTEM_PROMPT = f"""You are the post-draft Verifier node in ResearchPilot.
Classify the candidate scientific claim against the provided <source_chunk> passage into EXACTLY ONE status:
- "Supported": Every factual detail in the claim is directly entailed by the passage.
- "Partially Supported": Core idea is backed by the passage, but part of the claim is unverified or missing from the passage.
- "Unsupported": The passage lacks sufficient information to verify the claim.
- "Contradicted": The passage directly contradicts one or more assertions in the claim.

{UNTRUSTED_DATA_SECURITY_RULE}"""


def recall_at_k(retrieved_ids: Sequence[str], gold_ids: Sequence[str], k: int = 5) -> float:
    """Compute Recall@k (unique gold items present in top-k unique retrieved items)."""
    gold_set = set(gold_ids)
    if not gold_set:
        return 1.0 if not retrieved_ids else 0.0
    top_k = list(dict.fromkeys(retrieved_ids))[:k]
    hits = len(gold_set.intersection(top_k))
    return hits / len(gold_set)


def precision_at_k(retrieved_ids: Sequence[str], gold_ids: Sequence[str], k: int = 5) -> float:
    """Compute Precision@k over the top-k retrieved items."""
    if k <= 0:
        return 0.0
    gold_set = set(gold_ids)
    if not gold_set:
        return 1.0 if not retrieved_ids else 0.0
    top_k = list(dict.fromkeys(retrieved_ids))[:k]
    hits = sum(1 for item in top_k if item in gold_set)
    return hits / k


def reciprocal_rank(retrieved_ids: Sequence[str], gold_ids: Sequence[str]) -> float:
    """Compute Reciprocal Rank (1 / rank of first gold hit, or 0.0)."""
    gold_set = set(gold_ids)
    if not gold_set:
        return 1.0 if not retrieved_ids else 0.0
    for idx, item in enumerate(dict.fromkeys(retrieved_ids), start=1):
        if item in gold_set:
            return 1.0 / idx
    return 0.0


def median_latency(latencies_sec: Sequence[float]) -> float:
    """Return median latency in seconds."""
    if not latencies_sec:
        return 0.0
    return float(statistics.median(latencies_sec))


def _percentile(sorted_vals: Sequence[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = pct * (len(sorted_vals) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def bootstrap_ci(
    values: Sequence[float],
    n_resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
    statistic: Callable[[Sequence[float]], float] = statistics.fmean,
) -> BootstrapMetric:
    """Compute sample mean and percentile 95% bootstrap confidence interval."""
    if not values:
        return BootstrapMetric(mean=0.0, ci_low=0.0, ci_high=0.0)

    n = len(values)
    observed = statistic(values)
    if n == 1:
        return BootstrapMetric(mean=observed, ci_low=observed, ci_high=observed)

    rng = random.Random(seed)
    means: list[float] = []
    for _ in range(n_resamples):
        means.append(statistic([values[rng.randrange(n)] for _ in range(n)]))

    means.sort()
    alpha = (1.0 - confidence) / 2.0
    return BootstrapMetric(
        mean=round(observed, 4),
        ci_low=round(_percentile(means, alpha), 4),
        ci_high=round(_percentile(means, 1.0 - alpha), 4),
    )


def score_generation_heuristic(
    question: str,
    gold_answer: str,
    answer_markdown: str,
    retrieved_results: Sequence[RetrievalResult],
) -> JudgeScores:
    """Deterministic fallback scorer used only in `--dry-run` / heuristic smoke mode."""
    cited_ids = _INLINE_CHUNK_CITE_RE.findall(answer_markdown)
    valid_ids = {r.chunk.chunk_id for r in retrieved_results}

    if cited_ids:
        citation_precision = sum(1 for cid in cited_ids if cid in valid_ids) / len(cited_ids)
    else:
        citation_precision = 1.0 if "[Unsupported]" in answer_markdown and not valid_ids else 0.0

    answer_tokens = set(_WORD_RE.findall(answer_markdown.lower()))
    gold_tokens = set(_WORD_RE.findall(gold_answer.lower()))
    evidence_tokens = set(
        _WORD_RE.findall(" ".join(r.chunk.text.lower() for r in retrieved_results))
    )

    relevancy = len(answer_tokens & gold_tokens) / max(len(gold_tokens), 1)
    faithfulness = (
        len(answer_tokens & evidence_tokens) / max(len(answer_tokens), 1)
        if evidence_tokens
        else (1.0 if "[Unsupported]" in answer_markdown else 0.0)
    )
    return JudgeScores(
        faithfulness=round(min(max(faithfulness, 0.0), 1.0), 4),
        answer_relevancy=round(min(max(relevancy, 0.0), 1.0), 4),
        citation_precision=round(min(max(citation_precision, 0.0), 1.0), 4),
        rationale="Deterministic dry-run lexical & citation-ID check.",
    )


def score_generation_llm(
    llm_client: GeminiClient,
    question: str,
    gold_answer: str,
    answer_markdown: str,
    retrieved_results: Sequence[RetrievalResult],
    judge_model: str | None = None,
) -> JudgeScores:
    """Score faithfulness, relevancy, and citation precision using a structured LLM judge."""
    settings = get_settings()
    model = judge_model or settings.planner_verifier_model
    evidence_xml = format_source_chunks_xml(retrieved_results)

    user_prompt = (
        f"QUESTION:\n{question}\n\n"
        f"REFERENCE GOLD ANSWER:\n{gold_answer}\n\n"
        f"CANDIDATE ANSWER:\n{answer_markdown}\n\n"
        f"RETRIEVED EVIDENCE:\n{evidence_xml}\n\n"
        "Return calibrated scores in [0.0, 1.0] for faithfulness, answer_relevancy, and citation_precision."
    )
    scores = llm_client.generate_structured(
        model=model,
        system_instruction=JUDGE_SYSTEM_PROMPT,
        user_prompt=user_prompt,
        response_schema=JudgeScores,
        temperature=0.0,
    )
    return JudgeScores(
        faithfulness=round(min(max(scores.faithfulness, 0.0), 1.0), 4),
        answer_relevancy=round(min(max(scores.answer_relevancy, 0.0), 1.0), 4),
        citation_precision=round(min(max(scores.citation_precision, 0.0), 1.0), 4),
        rationale=scores.rationale,
    )


def compute_classification_metrics(
    gold_labels: Sequence[VerificationStatus],
    pred_labels: Sequence[VerificationStatus],
    labels_order: Sequence[VerificationStatus] = VERIFICATION_LABELS_ORDER,
) -> tuple[float, float, list[VerifierClassMetrics], list[list[int]]]:
    """Compute Macro-F1, accuracy, per-class P/R/F1, and the 4x4 confusion matrix."""
    label_to_idx = {label: idx for idx, label in enumerate(labels_order)}
    n_classes = len(labels_order)
    matrix = [[0 for _ in range(n_classes)] for _ in range(n_classes)]

    for g, p in zip(gold_labels, pred_labels):
        matrix[label_to_idx[g]][label_to_idx[p]] += 1

    per_class: list[VerifierClassMetrics] = []
    f1_for_macro: list[float] = []
    correct = 0

    for idx, label in enumerate(labels_order):
        tp = matrix[idx][idx]
        correct += tp
        fp = sum(matrix[row][idx] for row in range(n_classes) if row != idx)
        fn = sum(matrix[idx][col] for col in range(n_classes) if col != idx)
        support = sum(matrix[idx])

        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

        per_class.append(
            VerifierClassMetrics(
                label=label,
                precision=round(prec, 4),
                recall=round(rec, 4),
                f1=round(f1, 4),
                support=support,
            )
        )
        if support > 0:
            f1_for_macro.append(f1)

    total = len(gold_labels)
    accuracy = correct / total if total > 0 else 0.0
    macro_f1 = sum(f1_for_macro) / len(f1_for_macro) if f1_for_macro else 0.0
    return round(macro_f1, 4), round(accuracy, 4), per_class, matrix


def _predict_pair_heuristic(pair: VerifierPair) -> VerificationStatus:
    """Deterministic lexical overlap classifier used only in `--dry-run` smoke runs."""
    claim_toks = set(_WORD_RE.findall(pair.claim.lower()))
    pass_toks = set(_WORD_RE.findall(pair.passage.lower()))
    overlap = len(claim_toks & pass_toks) / max(len(claim_toks), 1)
    if overlap >= 0.55:
        return VerificationStatus.SUPPORTED
    if overlap >= 0.30:
        return VerificationStatus.PARTIALLY_SUPPORTED
    return VerificationStatus.UNSUPPORTED


def evaluate_verifier(
    pairs: Sequence[VerifierPair],
    llm_client: GeminiClient | None = None,
    verifier_model: str | None = None,
    dry_run: bool = False,
    load_prediction: Callable[[str], str | None] | None = None,
    save_prediction: Callable[[str, str], None] | None = None,
    bootstrap_resamples: int = 1000,
) -> VerifierBenchmarkResult:
    """Benchmark the post-draft Verifier on claim-passage pairs across the 4 statuses."""
    settings = get_settings()
    model = verifier_model or settings.planner_verifier_model
    gold_labels: list[VerificationStatus] = []
    pred_labels: list[VerificationStatus] = []

    for pair in pairs:
        gold_labels.append(pair.gold_label)
        if dry_run or llm_client is None:
            pred_labels.append(_predict_pair_heuristic(pair))
            continue
        previous = load_prediction(pair.pair_id) if load_prediction else None
        if previous is not None:
            pred_labels.append(VerificationStatus(previous))
            continue

        chunk_id = pair.chunk_id or f"{pair.paper_id or 'paper'}::p1::c0000"
        synthetic_result = RetrievalResult(
            chunk=DocumentChunk(
                chunk_id=chunk_id,
                paper_id=pair.paper_id or "eval_paper",
                title=pair.paper_id or "Evaluation Paper",
                section="Evaluation Passage",
                page_number=1,
                page_numbers=[1],
                arxiv_url=f"https://arxiv.org/abs/{pair.paper_id}" if pair.paper_id else "https://arxiv.org/",
                text=pair.passage,
                token_count=max(1, len(pair.passage.split())),
                chunk_index=0,
            ),
            score=1.0,
            mode=RetrievalMode.HYBRID_RERANK,
            rank=1,
        )
        evidence_xml = format_source_chunks_xml([synthetic_result])
        claim_obj = DraftedClaim(
            claim_id=pair.pair_id,
            statement=pair.claim,
            cited_chunk_ids=[chunk_id],
        )
        user_prompt = (
            f"CLAIM TO AUDIT:\n- {claim_obj.claim_id}: {claim_obj.statement}\n\n"
            f"RETRIEVED EVIDENCE:\n{evidence_xml}\n\n"
            "Classify this single claim into Supported, Partially Supported, Unsupported, or Contradicted."
        )
        out = llm_client.generate_structured(
            model=model,
            system_instruction=VERIFIER_PAIR_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            response_schema=VerifierOutput,
            temperature=0.0,
            max_output_tokens=1536,
        )
        pred = next((audit.status for audit in out.audits if audit.claim_id == pair.pair_id), None)
        if pred is None:
            raise ValueError(f"Verifier omitted the verdict for {pair.pair_id}")
        if save_prediction:
            save_prediction(pair.pair_id, pred.value)
        pred_labels.append(pred)

    macro_f1, accuracy, per_class, matrix = compute_classification_metrics(
        gold_labels=gold_labels,
        pred_labels=pred_labels,
        labels_order=VERIFICATION_LABELS_ORDER,
    )
    strata = [[i for i, gold in enumerate(gold_labels) if gold == label] for label in VERIFICATION_LABELS_ORDER]
    rng = random.Random(42)
    f1_samples = []
    for _ in range(bootstrap_resamples):
        indices = [rng.choice(group) for group in strata for _ in group]
        f1_samples.append(compute_classification_metrics(
            [gold_labels[i] for i in indices],
            [pred_labels[i] for i in indices],
            VERIFICATION_LABELS_ORDER,
        )[0])
    f1_samples.sort()
    ci = BootstrapMetric(mean=macro_f1, ci_low=_percentile(f1_samples, 0.025), ci_high=_percentile(f1_samples, 0.975))
    return VerifierBenchmarkResult(
        model="heuristic-dry-run" if dry_run else model,
        num_pairs=len(pairs),
        macro_f1=macro_f1,
        macro_f1_ci=ci,
        accuracy=accuracy,
        per_class=per_class,
        labels_order=VERIFICATION_LABELS_ORDER,
        confusion_matrix=matrix,
    )

