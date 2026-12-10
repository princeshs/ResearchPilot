"""Core Pydantic schemas for ResearchPilot V1 ingestion, chunking, and retrieval."""

from enum import Enum

from pydantic import BaseModel, Field, field_validator


class PaperMetadata(BaseModel):
    """Bibliographic and local-storage metadata for an arXiv scientific paper."""

    paper_id: str = Field(..., description="Canonical arXiv ID without version suffix, e.g. '1706.03762'.")
    title: str = Field(..., min_length=1)
    authors: list[str] = Field(default_factory=list)
    published: str = Field(default="", description="Publication timestamp or ISO date string from arXiv.")
    abstract: str = Field(default="")
    arxiv_url: str = Field(..., description="Canonical arXiv abstract URL.")
    pdf_url: str = Field(..., description="Direct arXiv PDF download URL.")
    pdf_path: str | None = Field(default=None, description="Local path to downloaded PDF file.")
    categories: list[str] = Field(default_factory=list)


class ParsedPage(BaseModel):
    """Extracted Markdown content and density metrics for a single PDF page."""

    page_number: int = Field(..., ge=1)
    markdown: str = Field(default="")
    char_count: int = Field(default=0, ge=0)


class ParsedDocument(BaseModel):
    """Structured Docling output preserving section/page provenance and OCR diagnostics."""

    paper_id: str
    title: str
    total_pages: int = Field(..., ge=1)
    total_chars: int = Field(..., ge=0)
    avg_chars_per_page: float = Field(..., ge=0.0)
    used_ocr: bool = Field(default=False)
    low_text_density: bool = Field(default=False)
    pages: list[ParsedPage] = Field(default_factory=list)
    full_markdown: str = Field(default="")


class DocumentChunk(BaseModel):
    """Token-bounded document chunk with strict citation and provenance metadata."""

    chunk_id: str = Field(..., min_length=1)
    paper_id: str = Field(..., min_length=1)
    title: str = Field(..., min_length=1)
    section: str = Field(..., min_length=1)
    page_number: int = Field(..., ge=1, description="Starting 1-indexed PDF page number for this chunk.")
    page_numbers: list[int] = Field(default_factory=list, description="All 1-indexed pages spanned by this chunk.")
    arxiv_url: str = Field(..., min_length=1)
    text: str = Field(..., min_length=1)
    token_count: int = Field(..., ge=1)
    chunk_index: int = Field(default=0, ge=0)

    @field_validator("page_numbers")
    @classmethod
    def _ensure_sorted_unique_pages(cls, value: list[int]) -> list[int]:
        return sorted(set(value))


class RetrievalMode(str, Enum):
    """Toggleable retrieval arms aligning with controlled ablations E1, E2, and E3."""

    VECTOR_ONLY = "vector_only"
    HYBRID = "hybrid"
    HYBRID_RERANK = "hybrid_rerank"


class RetrievalResult(BaseModel):
    """Ranked chunk returned by HybridRetriever with score provenance."""

    chunk: DocumentChunk
    score: float = Field(..., description="Primary ranking score for the active RetrievalMode.")
    mode: RetrievalMode
    rank: int = Field(..., ge=1)
    retrieval_score: float | None = Field(
        default=None,
        description="Dense cosine or RRF fusion score prior to Cross-Encoder reranking.",
    )
    rerank_score: float | None = Field(
        default=None,
        description="Cross-Encoder relevance logit when mode == 'hybrid_rerank'.",
    )


class VerificationStatus(str, Enum):
    """4-status post-draft claim verification taxonomy."""

    SUPPORTED = "Supported"
    PARTIALLY_SUPPORTED = "Partially Supported"
    UNSUPPORTED = "Unsupported"
    CONTRADICTED = "Contradicted"


class SubtaskQuery(BaseModel):
    """Decomposed research subtask and targeted retrieval query emitted by Planner."""

    subtask_id: str = Field(..., min_length=1)
    rationale: str = Field(..., min_length=1)
    search_query: str = Field(..., min_length=1)
    target_papers: list[str] = Field(default_factory=list)


class PlannerOutput(BaseModel):
    """Structured plan emitted by the Planner node."""

    subtasks: list[SubtaskQuery] = Field(..., min_length=1)
    arxiv_ids_to_fetch: list[str] = Field(
        default_factory=list,
        description="Explicit arXiv paper IDs mentioned in the query that may need ingestion.",
    )


class DraftedClaim(BaseModel):
    """Atomic scientific claim extracted alongside its supporting inline citations."""

    claim_id: str = Field(..., min_length=1)
    statement: str = Field(..., min_length=1)
    cited_chunk_ids: list[str] = Field(default_factory=list)


class WriterOutput(BaseModel):
    """Draft report and enumerated claims produced by the Analyst & Writer node."""

    report_markdown: str = Field(..., min_length=1)
    claims: list[DraftedClaim] = Field(default_factory=list)


class ClaimAudit(BaseModel):
    """Per-claim verification audit produced by the post-draft Verifier node."""

    claim_id: str = Field(..., min_length=1)
    statement: str = Field(..., min_length=1)
    status: VerificationStatus
    evidence_chunk_ids: list[str] = Field(default_factory=list)
    rationale: str = Field(..., min_length=1)
    suggested_followup_query: str | None = Field(default=None)


class VerifierOutput(BaseModel):
    """Structured verification verdict and follow-up search queries."""

    audits: list[ClaimAudit] = Field(default_factory=list)
    followup_queries: list[str] = Field(default_factory=list)
    needs_re_retrieval: bool = Field(default=False)


class VerificationSummary(BaseModel):
    """Aggregated claim verification counts across the 4 statuses."""

    total_claims: int = 0
    supported: int = 0
    partially_supported: int = 0
    unsupported: int = 0
    contradicted: int = 0
    needs_re_retrieval: bool = False


class CitationEntry(BaseModel):
    """Resolved provenance metadata for a cited chunk."""

    chunk_id: str
    paper_id: str
    title: str
    section: str
    page_number: int
    arxiv_url: str


class FinalResearchReport(BaseModel):
    """Final audited multi-agent report returned to callers and SSE clients."""

    query: str
    report_markdown: str
    claims: list[ClaimAudit] = Field(default_factory=list)
    verification_summary: VerificationSummary
    iterations_executed: int = Field(..., ge=0)
    retrieved_chunk_ids: list[str] = Field(default_factory=list)
    citations: list[CitationEntry] = Field(default_factory=list)


class SingleCallReport(BaseModel):
    """Baseline single-LLM report output for controlled E1-E3 ablations."""

    query: str
    mode: RetrievalMode
    model: str
    report_markdown: str
    retrieved_results: list[RetrievalResult] = Field(default_factory=list)
    citations: list[CitationEntry] = Field(default_factory=list)


class S2CitationRef(BaseModel):
    """Lightweight citation or reference node returned by Semantic Scholar Graph API."""

    paper_id: str | None = None
    arxiv_id: str | None = None
    doi: str | None = None
    title: str = ""
    year: int | None = None


class S2PaperRecord(BaseModel):
    """Cached Semantic Scholar paper record including citation and reference lists."""

    s2_paper_id: str
    arxiv_id: str | None = None
    doi: str | None = None
    title: str
    abstract: str = ""
    year: int | None = None
    venue: str = ""
    authors: list[str] = Field(default_factory=list)
    citation_count: int = 0
    reference_count: int = 0
    citations: list[S2CitationRef] = Field(default_factory=list)
    references: list[S2CitationRef] = Field(default_factory=list)
    url: str = ""

