# ResearchPilot roadmap

ResearchPilot helps a researcher synthesize findings across papers and inspect the evidence behind each claim. The application retrieves page-linked passages, drafts a comparative report, audits its claims, and exports the result in Markdown and PDF. The research deliverable measures whether hybrid retrieval, orchestration, and graph traversal improve the evidence and answers under a controlled protocol. [Project proposal, pp. 2–5](../ResearchPilotProblemStatementandSolution.pdf)

**Status on 11 December 2026.** The application and evaluation pipeline are implemented. The engineering checks have exercised ingestion, retrieval, the bounded agent workflow, Neo4j traversal, and browser exports. The controlled benchmark and final demo are complete. The scorecard and reproducibility evidence are published below. The results met the verifier target, the E4 absolute faithfulness target and the E5 latency budget. The relative improvement targets were missed.

## Release milestones

| Release | Scope | Completion evidence |
|---|---|---|
| V1 · Evidence and retrieval · Weeks 1–3 | Cache academic metadata and PDFs, parse with Docling and OCR, preserve PDF pages in chunks, and index dense and BM25 representations in Qdrant. Freeze human-reviewed development, held-out, QASPER and verifier labels. | The five-paper smoke test covers arXiv ingestion, native PDF upload and scanned PDF upload. The repaired index contains 63 papers and 5,643 chunks. The public benchmark snapshot contains 61 papers and 5,495 chunks. |
| V2 · Audited reports and E1–E4 · Weeks 4–6 | Stream Planner → Researcher → Writer → Verifier over FastAPI SSE. Audit claims into four statuses, retry weak evidence at most twice, expose sources in the UI, and benchmark the retrieval and orchestration arms. | The browser demo produced a live report with verified page links. Controlled fixtures exercised abstention, the retry cap, and stream errors. The scorer and development sweep passed. The controlled run completed E1–E4 and the 100-pair verifier evaluation. |
| V3 · GraphRAG and release · Weeks 7–8 | Canonicalize scientific entities in Neo4j, add source-grounded graph candidates to the existing reranker, compare E5 with E4, and document a reproducible release. | A public graph import created 61 paper nodes and 24 scientific relationships. A live GraphRAG answer cited a Neo4j-returned passage, and the clean source snapshot produced checked Markdown and PDF exports. The controlled E5 comparison and release scorecard are published. |

## Architecture and operating limits

- Use arXiv for discovery and local SQLite caches for metadata, with Semantic Scholar metadata used for citation edges when available. Docling parses native PDFs and uses OCR when needed. Page and section metadata flow through chunking, the Qdrant index and the report. Docling flattened one oversized T5 table while retaining its text.
- Qdrant combines dense retrieval and BM25. The cross-encoder reranks candidates and applies the development threshold of −4. The proposal’s cross-paper corpus includes Transformer and diffusion papers and distractors.
- The Writer drafts claims before the Verifier assigns Supported, Partially Supported, Unsupported or Contradicted. A bounded follow-up loop can gather missing evidence. The reader sees the final audit and source references in the UI and exports.
- Neo4j stores Paper, Author, Model, Dataset and Metric nodes with bibliographic and source-grounded scientific relationships. Canonicalization uses acronym aliases and a 0.90 similarity threshold. The curated scientific relationships cover a subset of the corpus.
- The evaluated deployment is local and single-user. PostgreSQL, multi-user concurrency, and Docker packaging are optional extensions under the proposal.

## Engineering verification

The 11 December audit addressed four issues. Same-name uploads now receive content-derived IDs and retain their own source files. A truncated SSE connection now reports an error. The runner rejects duplicate checkpoint IDs and uses the local index when `--qdrant-path` is supplied. The Verifier retains omitted drafted claims as Unsupported and rejects positive or contradictory verdicts that lack a retrieved citation. The changed audit behavior has its own checkpoint protocol version.

- The frontend production build passes. The SSE checks cover fragmented events, successful completion, malformed events, server errors, and stream truncation.
- The five-paper ingestion regression passed on 11 December, indexing 458 chunks and matching a citation to a source PDF page for each paper. The two uploads shared a filename with each other and a cached arXiv PDF. Each retained its own content and identity. The scanned page triggered OCR.
- The offline E1–E5 sample exercised all retrieval paths against local Qdrant and Neo4j, with separate QASPER and verifier records. The FastAPI checks passed for health, malformed ingestion requests, same-name upload isolation, and the two-retry cap. [Offline audit sample](../experiments/results/release_demo/audit_sample/benchmark_dry_run.md)
- The prior clean-copy browser demo checked citation `1810.04805::p1::c0001` against BERT PDF page 1. Claim statuses and chunk IDs survived both export formats. [Markdown](../experiments/results/release_demo/researchpilot-report.md) · [PDF](../experiments/results/release_demo/researchpilot-report.pdf)
- The Neo4j T5–GLUE–RoBERTa path resolved to `1907.11692::p7::c0034` on RoBERTa PDF page 7. A separate live GraphRAG report cited the BERT abstract that Neo4j supplied. [Graph path](../experiments/results/release_demo/graph-citation-check.json) · [Live report](../experiments/results/release_demo/live-graph-report.json)
- The frozen datasets contain 10 development questions, 30 cross-paper held-out questions with 127 evidence references, 100 verifier pairs, and five official QASPER questions. The QASPER index has 85 chunks across two papers. [Frozen input hashes](../experiments/results/frozen_inputs/SHA256SUMS)

## Reproduce the controlled evaluation

### 1. Verify the controlled inputs

Restore the exact local indexes and public graph metadata using the README. Check the frozen input hashes and use an empty evaluation Neo4j database. The two local PDFs from the 63-paper development index are outside the live benchmark scope. The live dataset uses 61 public arXiv papers plus the separate public QASPER sample. [Setup and archive restoration](../README.md#5-reproduce-the-evaluation)

```bash
FROZEN=experiments/results/frozen_inputs
INDEX=qdrant_data/public_arxiv_eval
OUTPUT=experiments/results/controlled_flash_lite
(cd "$FROZEN" && sha256sum -c SHA256SUMS)
export QDRANT_URL=
export RERANKER_MIN_SCORE=-4
backend/.venv/bin/python backend/scripts/build_scientific_graph.py \
  --manifest "$FROZEN/corpus_manifest.json" --facts "$FROZEN/graph_facts.json" \
  --qdrant-path "$INDEX" --collection researchpilot_chunks
```

### 2. Run the controlled evaluation

Use `gemini-3.5-flash-lite` for the writer, planner, verifier and judge. This approved model choice supersedes the writer model named in the proposal. Use Gemini credentials with available quota for the full run. Keep the writer, thinking level, five-chunk budget and evaluator settings fixed across arms. Run QASPER separately within the benchmark’s E1–E4 procedure. The development sweep tied at −4, −2 and 0 on Recall@5, Precision@5 and MRR, so the benchmark uses the existing −4 default. The verifier uses categorical verdicts.

| Arm | Configuration |
|---|---|
| E1 | Dense retrieval and single-call generation |
| E2 | Dense and BM25 retrieval and single-call generation |
| E3 | E2 with cross-encoder reranking |
| E4 | Hybrid retrieval, reranking and the four-node workflow |
| E5 | E4 with Neo4j graph candidates |

```bash
export PLANNER_VERIFIER_MODEL=gemini-3.5-flash-lite
export WRITER_THINKING_LEVEL=MEDIUM
backend/.venv/bin/python backend/scripts/run_evaluation.py \
  --test-file "$FROZEN/test_questions.json" --verifier-file "$FROZEN/verifier_pairs.json" \
  --qdrant-path "$INDEX" --collection researchpilot_chunks --arms E1 E2 E3 E4 E5 \
  --include-qasper --qasper-file "$FROZEN/qasper.json" \
  --qasper-qdrant-path qdrant_data/qasper-v03-sample/index \
  --writer-model gemini-3.5-flash-lite --judge-model gemini-3.5-flash-lite \
  --judge-mode llm --bootstrap-resamples 1000 --output-dir "$OUTPUT"
```

The earlier Flash-Lite writer trial stopped at E4 TEST-19 after Gemini exhausted daily quota. Its 108 completed records remain in `experiments/results/live_final/benchmark_checkpoint.sqlite3` as evidence of the pre-audit verifier protocol. Start the updated run in the new output directory so its scorecard reflects the current verifier behavior. Resume any interruption with the same command and output directory.

The completed run is identified by protocol `df741fec309c8925b3af39c55baaf1fd4a8ca847260e25796e016e79955a34aa`. The checkpoint also contains one record from a separate quota-limited attempt. Use the report’s protocol ID when auditing the checkpoint.

Accept the controlled report once it has exactly 30 unique held-out questions in each arm, five QASPER questions in each of E1–E4, 100 verifier predictions, and a recorded protocol fingerprint. Review failed cases and confirm the recorded writer, judge, thinking level, budget and corpus before interpreting results.

## Final scorecard

All 150 held-out records, 20 QASPER records and 100 verifier predictions matched the completed checkpoint. Retrieved chunk IDs resolved in the corresponding index and stayed within the five-chunk budget. Flash-Lite served as writer, planner, judge and verifier with the configured MEDIUM writer thinking level. The run used 1,000 bootstrap resamples and 95% intervals. Differences are paired by question.

| Proposal outcome | Target | Observed with 95% intervals | Result |
|---|---|---|---|
| Hybrid retrieval and reranking | E3 Recall@5 lift over E1 ≥ 10 percentage points | −4.44 pp [−11.5, +1.6] | Missed |
| Orchestration | E4 faithfulness ≥ 0.85 and E4 lift over E3 ≥ 5 pp on both faithfulness and citation precision | E4 faithfulness 0.995 [0.985, 1.000]. Faithfulness lift +0.80 pp [−1.0, +2.9]. Citation precision lift −0.50 pp [−8.8, +5.2]. | Absolute faithfulness passed. Both lift targets were missed. |
| GraphRAG | E5 Recall@5 lift over E4 ≥ 5 pp and median latency < 90 s | Recall lift −0.56 pp [−8.0, +7.0]. Median latency 18.62 s [17.66, 21.99]. | Latency passed. Recall lift was missed. |
| Verification | Macro-F1 ≥ 0.80 across four statuses | 0.922 [0.863, 0.962], with 92% accuracy | Passed |

The small QASPER sample, curated graph coverage and repeated verifier claim templates limit generalization. The verifier benchmark caps responses at 1,536 tokens. On schema-validation failure, the Gemini client allows two retries and raises the retry temperature to at least 0.2. The report retains the protocol fingerprint and individual records.

[Final submission report and demo](FINAL_REPORT.md) · [Live report](../experiments/results/controlled_flash_lite/e1_e5_benchmark.md) · [Per-question JSON](../experiments/results/controlled_flash_lite/e1_e5_benchmark.json)
