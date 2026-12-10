"""Pydantic schemas for evaluation datasets, IR/generation metrics, bootstrap CIs, and reports."""

from __future__ import annotations

from pydantic import BaseModel, Field

from backend.app.schemas import VerificationStatus


class CorpusManifestEntry(BaseModel):
    """Manifest entry for one paper indexed in the evaluation corpus."""

    paper_id: str
    title: str
    cluster: str
    chunk_count: int = Field(..., ge=0)
    total_pages: int = Field(default=0, ge=0)
    used_ocr: bool = False
    arxiv_url: str


class CorpusManifest(BaseModel):
    """Complete manifest saved at `data/eval/corpus_manifest.json`."""

    total_papers: int
    total_chunks: int
    clusters: dict[str, int] = Field(default_factory=dict)
    papers: list[CorpusManifestEntry] = Field(default_factory=list)


class EvalQuestion(BaseModel):
    """Single-paper or multi-paper question for dev threshold tuning or E1-E4 testing."""

    question_id: str
    question: str
    gold_answer: str
    gold_paper_ids: list[str] = Field(default_factory=list)
    gold_chunk_ids: list[str] = Field(default_factory=list)
    question_type: str = Field(default="multi_hop")
    cluster: str = Field(default="transformer")
    needs_chunk_verification: bool = Field(default=True)
    source: str | None = None
    source_sha256: str | None = None


class VerifierPair(BaseModel):
    """Labeled claim-passage pair used to benchmark Verifier Macro-F1."""

    pair_id: str
    claim: str
    passage: str
    paper_id: str = ""
    chunk_id: str = ""
    gold_label: VerificationStatus
    needs_human_review: bool = Field(default=True)


class BootstrapMetric(BaseModel):
    """Mean metric value with 95% bootstrap confidence interval bounds."""

    mean: float
    ci_low: float
    ci_high: float


class JudgeScores(BaseModel):
    """Structured LLM-as-judge scores for a single generated response."""

    faithfulness: float = Field(..., ge=0.0, le=1.0)
    answer_relevancy: float = Field(..., ge=0.0, le=1.0)
    citation_precision: float = Field(..., ge=0.0, le=1.0)
    rationale: str = Field(default="")


class QuestionEvalRecord(BaseModel):
    """Per-question trace and metrics inside an ablation arm."""

    question_id: str
    question: str
    gold_granularity: str = Field(description="'chunk_id' when gold_chunk_ids present, else 'paper_id'.")
    retrieved_chunk_ids: list[str] = Field(default_factory=list)
    retrieved_paper_ids: list[str] = Field(default_factory=list)
    recall_at_5: float
    precision_at_5: float
    mrr: float
    latency_sec: float
    faithfulness: float
    answer_relevancy: float
    citation_precision: float
    abstained: bool = False
    answer_preview: str = ""
    answer_markdown: str = ""
    expected_abstention: bool = False
    question_type: str = "multi_hop"


class ArmBenchmarkResult(BaseModel):
    """Aggregated results with 95% bootstrap CIs for one ablation arm (E1-E4)."""

    arm_name: str
    retrieval_mode: str
    orchestration: str
    writer_model: str
    judge_model: str
    num_questions: int
    recall_at_5: BootstrapMetric
    precision_at_5: BootstrapMetric
    mrr: BootstrapMetric
    faithfulness: BootstrapMetric
    answer_relevancy: BootstrapMetric
    citation_precision: BootstrapMetric
    median_latency_sec: float
    latency_ci: BootstrapMetric | None = None
    abstention_count: int = 0
    correct_abstentions: int = 0
    per_question: list[QuestionEvalRecord] = Field(default_factory=list)


class VerifierClassMetrics(BaseModel):
    """Precision, recall, F1, and support for one verification status."""

    label: VerificationStatus
    precision: float
    recall: float
    f1: float
    support: int


class VerifierBenchmarkResult(BaseModel):
    """Verifier reliability metrics across the 4 statuses."""

    model: str
    num_pairs: int
    macro_f1: float
    macro_f1_ci: BootstrapMetric | None = None
    accuracy: float
    per_class: list[VerifierClassMetrics] = Field(default_factory=list)
    labels_order: list[VerificationStatus] = Field(default_factory=list)
    confusion_matrix: list[list[int]] = Field(
        default_factory=list,
        description="Rows = gold labels, Cols = predicted labels, ordered by labels_order.",
    )


class TargetCheckResult(BaseModel):
    """Pass/fail status for one pre-registered project success criterion."""

    name: str
    target_description: str
    observed_value: str
    passed: bool | None = Field(
        default=None,
        description="True/False when required arms ran; None if required arms were skipped.",
    )


class BenchmarkReport(BaseModel):
    """Full JSON artifact written to `experiments/results/e1_e4_benchmark.json`."""

    dataset_path: str
    qdrant_collection: str
    writer_model: str
    judge_model: str
    bootstrap_resamples: int
    arms: dict[str, ArmBenchmarkResult] = Field(default_factory=dict)
    qasper_arms: dict[str, ArmBenchmarkResult] = Field(default_factory=dict)
    verifier_benchmark: VerifierBenchmarkResult | None = None
    protocol_id: str = ""
    writer_thinking_level: str = ""
    evidence_budget: int = 5
    dry_run: bool = False
    paired_deltas: dict[str, BootstrapMetric] = Field(default_factory=dict)
    target_checks: list[TargetCheckResult] = Field(default_factory=list)

