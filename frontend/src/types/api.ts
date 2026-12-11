export type RetrievalMode = "vector_only" | "hybrid" | "hybrid_rerank";

export type RetrievalSelection = RetrievalMode | "graph_rag";

export type NodeName = "planner" | "researcher" | "writer" | "verifier";

export type VerificationStatus =
  | "Supported"
  | "Partially Supported"
  | "Unsupported"
  | "Contradicted";

export interface HealthResponse {
  status: string;
  collection: string;
  indexed_chunks: number;
  gemini_configured: boolean;
  graph_configured?: boolean;
  models: {
    planner_verifier: string;
    writer: string;
    writer_thinking_level: string;
    dense_embeddings: string;
    sparse_embeddings: string;
    reranker: string;
  };
}

export interface IngestPaperSummary {
  paper_id: string;
  title: string;
  total_pages: number;
  chunks_indexed: number;
  used_ocr: boolean;
  low_text_density: boolean;
}

export interface IngestResponse {
  papers: IngestPaperSummary[];
  total_chunks_indexed: number;
  collection_chunk_count: number;
}

export interface NodeChunkPreview {
  chunk_id: string;
  paper_id: string;
  title: string;
  section: string;
  page_number: number;
  score: number;
}

export interface VerificationSummary {
  total_claims: number;
  supported: number;
  partially_supported: number;
  unsupported: number;
  contradicted: number;
  needs_re_retrieval: boolean;
}

export interface NodeTransitionEvent {
  node: NodeName;
  iteration: number | null;
  node_trace: NodeName[];
  subtasks?: Array<{
    subtask_id: string;
    rationale: string;
    search_query: string;
    target_papers: string[];
  }>;
  arxiv_ids_to_fetch?: string[];
  retrieved_count?: number;
  top_chunks?: NodeChunkPreview[];
  draft_chars?: number;
  claims_count?: number;
  verification_summary?: VerificationSummary | null;
  should_retry?: boolean;
  pending_followup_queries?: string[];
}

export interface ClaimAudit {
  claim_id: string;
  statement: string;
  status: VerificationStatus;
  evidence_chunk_ids: string[];
  rationale: string;
  suggested_followup_query?: string | null;
}

export interface CitationEntry {
  chunk_id: string;
  paper_id: string;
  title: string;
  section: string;
  page_number: number;
  arxiv_url: string;
}

export interface FinalResearchReport {
  query: string;
  report_markdown: string;
  claims: ClaimAudit[];
  verification_summary: VerificationSummary;
  iterations_executed: number;
  retrieved_chunk_ids: string[];
  citations: CitationEntry[];
}

export interface ResearchStreamRequest {
  query: string;
  retrieval_mode: RetrievalMode;
  top_k_per_query: number;
  max_iterations: number;
  use_graph?: boolean;
}

export interface KnownPaperRecord {
  paper_id: string;
  title: string;
  source: "ingested" | "cited";
  arxiv_url?: string;
  total_pages?: number;
  chunks_indexed?: number;
  used_ocr?: boolean;
  last_seen_at: string;
}

export interface ResearchSession {
  id: string;
  query: string;
  retrievalSelection: RetrievalSelection;
  createdAt: string;
  elapsedMs: number | null;
  report: FinalResearchReport | null;
  nodeEvents: Partial<Record<NodeName, NodeTransitionEvent>>;
  nodeHistory: NodeTransitionEvent[];
  errorMessage: string | null;
}
