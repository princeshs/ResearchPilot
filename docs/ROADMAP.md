# ResearchPilot completion roadmap

The [project proposal, pp. 3–5](../ResearchPilotProblemStatementandSolution.pdf) defines the scope and success criteria. The release windows below follow its original eight-week schedule. Start at the first open gate in this checkout. Use GPT-6.2 Sol at High reasoning effort for every remaining task. The application and benchmark use the Gemini model stack specified in the proposal.

| Release | Proposal window | Deliverable |
|---|---|---|
| V1 | Weeks 1–3 | Reproducible evidence index and human-reviewed evaluation data |
| V2 | Weeks 4–6 | Live audited report and controlled E1–E4 results |
| V3 | Weeks 7–8 | Canonicalized Neo4j retrieval, E5 results, report export and final write-up |

## V1 · Establish trustworthy evidence

1. **Reconcile the index · High.** Compare the 63-paper manifest (5,643 chunks) against the local Qdrant collection (5,592 points observed). Group differences by paper, then compare expected and stored chunk IDs and page metadata. Inspect the manifest builder, chunker and indexer to find the cause. Verify any repair in a separate collection. **Done when** per-paper counts reconcile, sampled passages resolve to their PDF pages, and repeating ingestion preserves the expected IDs.
2. **Verify ingestion · High.** Extend the existing three-paper verification to the proposal’s five-paper smoke test. Include arXiv and upload entry points and inspect examples with tables, equations and low-text pages. **Done when** the run records five paper IDs, parsing outcomes, and at least one checked page citation per paper.
3. **Freeze the labels · High, with human review.** Use the existing candidate exporter to prepare passages for the 10 development questions, 30 held-out questions and 100 verifier pairs. Include passages from every paper needed for a multi-hop answer. Preserve deliberate abstention cases. A human checks evidence and assigns or confirms verifier labels across all four statuses. Verify provenance for the four single-paper examples and import a traceable QASPER sample if needed. **Done when** every answerable item points to reviewed evidence, each verifier pair has a human decision, and dataset and index versions are recorded together.

## V2 · Measure the existing application

4. **Exercise the user workflow · High.** Start FastAPI and Vite. Submit a cross-paper question through the UI, open a citation, and check the quoted evidence. Exercise an insufficient-evidence case, the bounded retry path and a quota error. Use a controlled fixture for failure paths that are hard to trigger live. **Done when** a live run produces a report with page citations and a claim audit, and the failure-path checks show how the stream terminates.
5. **Validate the experiment · High.** Inspect the evaluation runner’s paper-ID fallback before scoring. Score answerable multi-hop questions against reviewed chunk IDs, and score abstentions separately. Tune on development questions only. Fix the writer and thinking level across arms, record evidence budgets and judge settings, and preserve per-question outputs. Check that confidence intervals for arm differences use paired questions. **Done when** a small pilot produces inspectable records and hand-calculated retrieval and verifier examples agree with the scorer.
6. **Run E1–E4 and the verifier benchmark · High.** Run dense single-call (E1), hybrid single-call (E2), hybrid plus reranking single-call (E3), and the four-node workflow (E4) on the frozen data. Keep QASPER results separate. Estimate quota from the pilot and preserve completed records across interruptions. **Done when** the results identify the live models, dataset version, completed and failed cases, per-arm metrics, 95% intervals and verifier confusion matrix. Keep the existing dry-run report distinguishable from live results.

## V3 · Test whether the graph adds value

7. **Build the scientific graph · High.** Implement Paper, Author, Model, Dataset and Metric nodes with AUTHORED_BY, CITES, PROPOSES, EVALUATED_ON and REPORTS_METRIC relationships. Use cached metadata for bibliographic edges and retain source chunk and page references for extracted scientific claims. Apply the proposal’s acronym map and 0.90 cosine-similarity threshold. **Done when** re-ingestion preserves identities, known aliases merge, distinct near-matches remain distinct, and a two-paper traversal resolves to source evidence.
8. **Integrate E5 · High.** Add graph-assisted retrieval to the Researcher. Map graph results to existing citation-bearing chunks, deduplicate and rank them, and reuse the Writer and Verifier. Compare E5 against E4 with the same questions, writer, evidence budget and scoring. Measure end-to-end latency including graph traversal. **Done when** the runner reports the paired E5–E4 multi-hop Recall@5 difference and E5 median latency, and an example answer can be traced from graph path to cited pages.
9. **Deliver the project · High.** Export the final report to Markdown and PDF with citations and claim statuses intact. Update the README with setup, corpus version, exact benchmark commands, E1–E5 results and limitations. Repeat a documented demo from a fresh checkout. **Done when** another developer can start the app, inspect an audited report, export it and reproduce a benchmark sample.

## Final scorecard

Use the proposal’s 1,000-resample bootstrap protocol and report 95% intervals with observed results. A missed target is a research finding. Preserve the frozen test set and explain the outcome.

| Claim | Pre-registered target |
|---|---|
| Retrieval improves | E3 multi-hop Recall@5 exceeds E1 by at least 10 percentage points. |
| Orchestration improves report quality | E4 faithfulness is at least 0.85. Faithfulness and citation precision each exceed E3 by at least 5 percentage points. |
| Graph traversal improves cross-paper retrieval within the latency budget | E5 multi-hop Recall@5 exceeds E4 by at least 5 percentage points. E5 median end-to-end latency is under 90 seconds. |
| Claim verification is reliable | Verifier Macro-F1 is at least 0.80 on approximately 100 human-labeled pairs. |

## Task 1 results · 10 December 2026

| Paper ID | Manifest chunks | Active index points | Difference in the active index |
|---|---:|---:|---:|
| `2005.14165` · GPT-3 | 269 | 224 | −45 |
| `2006.11239` · DDPM | 65 | 32 | −33 |
| `2302.13971` · LLaMA | 167 | 96 | −71 |
| `2603.15031v1` · Local PDF upload outside the corpus | 0 | 98 | +98 |
| **Total, including papers that matched** | **5,643** | **5,592** | **−51** |

Regenerating chunks from the parse cache reproduced all manifest counts. The incomplete papers contained exact prefixes of their regenerated chunks, ending at 32-point batch boundaries. That pattern is consistent with an interrupted indexing run, though the exact triggering event remains unknown. The corpus builder's previous `--skip-existing` path accepted any indexed point as proof that the paper was complete. It now compares the live per-paper count with the manifest and rebuilds mismatches.

The isolated local index is `qdrant_data/task1_eval.CBkOiv`, collection `researchpilot_chunks`. It contains 63 papers and 5,643 points. The repair rebuilt the three incomplete papers with `build_eval_corpus.py --skip-existing --fail-fast` and excluded the 98 upload points from the isolated index. The default index still serves the original local library. Use the isolated path for corpus-specific checks.

PDF page checks with `pdftotext` matched the restored citations `2005.14165::p70::c0249`, `2006.11239::p7::c0034`, and `2302.13971::p19::c0138`.

**Completion gate passed in the isolated collection.** After a second ingestion of the three repaired papers, the full collection retained the same point IDs and every stored payload matched regenerated text and page metadata. The point-ID set SHA-256 was `4f8cff039a4a640a9174f2912a582090e2ac196616662bc6ce0b59ea43f25d48` on both runs.

## Task 2 results · 10 December 2026

**Completion gate passed.** The smoke test exercised both FastAPI ingestion formats in a temporary Qdrant collection. It parsed five inputs from cached source PDFs, matched each listed chunk against its cited PDF page, and indexed 458 chunks. The U-Net input was an image-only copy of the first page. Docling detected zero native text, ran OCR, and recovered text that matched the original PDF page.

| Paper ID | Entry point | PDF pages | Indexed chunks | Checked citation |
|---|---|---:|---:|---|
| `1706.03762` | arXiv | 15 | 47 | `1706.03762::p1::c0002` |
| `1810.04805` | arXiv | 16 | 70 | `1810.04805::p1::c0003` |
| `1910.10683` | arXiv | 67 | 274 | `1910.10683::p1::c0002` |
| `2006.11239` | PDF upload | 25 | 65 | `2006.11239::p1::c0002` |
| `1505.04597-scan` | Scanned PDF upload | 1 | 2 | `1505.04597-scan::p1::c0000` |

The parsed Transformer PDF retained Markdown tables and the attention equation. Docling flattened an oversized table on T5 page 57 to one cell while retaining its text. Dense search, hybrid search, and hybrid search with reranking all returned the Transformer attention passage on page 4 first.

Run `backend/.venv/bin/python backend/scripts/test_v1_retrieval.py` from the repository root with Poppler installed.

## Tasks 3–9 progress · 10 December 2026

| Task | Status | Evidence and remaining gate |
|---|---|---|
| **3. Freeze the labels** | Human review pending | Exported full, per-paper evidence candidates for all 30 test questions and 9 answerable development questions. The tenth development question is an abstention. Prepared 100 provisional verifier pairs across the four proposed statuses, replacing the starter file’s repeated seeds in the review pack. The development review is complete. Human decisions are pending for the test questions and verifier pairs. |
| **4. Exercise the user workflow** | Passed | The live BERT/T5 pilot on a dedicated 344-chunk public arXiv index streamed a final report with 14 citations and four claim audits. A subsequent Chrome session used the UI, matched indexed citation `1910.10683::p11::c0032` against T5 PDF page 11, and exported both formats. Controlled fixtures exercised an empty retrieval, the two-retry cap, and terminal SSE quota errors. |
| **5. Validate the experiment** | Harness verified. Tuning pending | Live scoring requires reviewed and resolvable chunk IDs. The runner fixes a five-chunk evidence budget, constrains single-paper questions to the source paper, reports abstentions separately, and computes paired bootstrap intervals. Hand-calculated retrieval and verifier checks passed. Development-set tuning awaits reviewed labels. |
| **6. Run E1–E4 and the verifier benchmark** | Live benchmark pending | The offline pilot exercised all arms and stored per-question reports, source IDs, metrics and verifier results. SQLite checkpoints retain completed question records and predictions across interruptions. Dry-run model stubs and heuristic scores measure execution. The controlled run requires reviewed datasets and an authorized corpus. |
| **7. Build the scientific graph** | Import and traversal verified | Loaded 63 paper nodes and 24 source-grounded scientific relationships into a local Neo4j fixture. A second import preserved relationship counts. The GLUE path joined T5 and RoBERTa, returning `1907.11692::p7::c0034`. The LDM alias resolved to `2112.10752::p2::c0006`. The curated fact set covers a subset of the corpus. The extractor produced 90 lexical candidates for expansion. |
| **8. Integrate E5** | Integrated and dry-run verified | The Researcher resolves Neo4j candidates back to Qdrant passages, deduplicates them with hybrid hits, and uses the shared reranker and citation pipeline. The E5 pilot ran against live local Neo4j. The Recall@5 and latency targets await the controlled E4/E5 comparison. |
| **9. Deliver the project** | Exports and demo verified. Final scorecard pending | Chrome downloaded Markdown and produced a printed PDF containing claims and sources. A clean source copy passed the production frontend build and the E1–E5 dry run. Repeating the command reused every completed question record. The README documents the GraphRAG setup, evaluation and exports. Publish controlled results once Tasks 3, 5, 6 and 8 pass their remaining gates. |

### Evaluation review pack

- `data/eval/question_candidates.json` contains per-paper candidate chunks for development and held-out test questions. Record reviewed evidence IDs in the corresponding question file and clear `needs_chunk_verification` after review. Preserve the abstention case.
- `data/eval/verifier_candidates.json` contains 100 drafts, including 20 distinct legacy seeds. For each accepted draft, record the final claim, exact passage, chunk ID, paper ID and human-assigned status in `verifier_pairs.json`. Replace ambiguous or repetitive drafts before clearing `needs_human_review`.
- `data/eval/qasper_v03_candidates.json` contains five official [QASPER v0.3 test questions](https://github.com/allenai/qasper-led-baseline) from `1911.10742` and `1904.09131`. The official split had no normalized title match with the 63-paper corpus. The separate index is `qdrant_data/qasper-v03-sample/index` and its 85 chunks need evidence mapping. The archive SHA-256 is `72a52a41193e2838b8074f80ac074b94f956b84886c36a61c58a7df4171bdd72`.
- [Recorded dry-run pilot](../experiments/results/roadmap_pilot/benchmark_dry_run.md) covers E1–E5. Compare the controlled results against the proposal’s scorecard after freezing the labels. The inspected 63-paper corpus includes two local PDF IDs, `adam` and `applsci-14-04316`. All live calls in the pilot were confined to the authorized public BERT and T5 PDFs.

### Completion audit · 10 December 2026

The project remains open at Task 3. A fresh frontend production build passed, and the repaired index contains 5,643 stored points, matching the manifest total. The five-paper ingestion, browser export and Neo4j traversal checks above are prior run records. Both saved benchmark reports identify their generator and judge as dry-run configurations.

| Order | Remaining work | Evidence required to close |
|---|---|---|
| 1 · Task 3 | Codex reviewed DEV-01 through DEV-09 and recorded 25 indexed evidence passages covering both source papers for each question. The user confirmed all nine evidence selections in dev_questions.json. Next, review all 30 test questions and all 100 verifier pairs. Preserve the development abstention. Resolve the provenance of the four starter single-paper questions and map the five official QASPER candidates to their separate index. | Reviewed labels and resolvable evidence IDs, versioned alongside the matching corpus manifest. The local candidate packs are Git-ignored, so record how to regenerate or retrieve the exact review inputs. |
| 2 · Task 5 | Tune retrieval on the reviewed development set and freeze the configuration before scoring held-out questions. | Recorded settings and dataset versions shared across the comparison arms. |
| 3 · Tasks 6 and 8 | Run the live E1–E5 comparison and verifier benchmark. The existing Gemini authorization covers public arXiv passages. Establish provenance for the two local PDF entries or exclude them and document the resulting evaluation scope before sending passages. | Per-question results, paired differences with 95% intervals, E5 latency and verifier Macro-F1. |
| 4 · Task 9 | Publish the four observed outcomes and limitations, then reproduce a benchmark sample from the documented setup. | Final scorecard and reproducible commands in the README, including any missed targets. |

The E3 development sweep over reranker thresholds −4, −2 and 0 produced identical Recall@5 (0.269), Precision@5 (0.156) and MRR (0.383) on the repaired index. Retain the default −4. The public arXiv evaluation index at `qdrant_data/public_arxiv_eval` contains 61 manifest-matched papers and 5,495 chunks after excluding the two local PDF entries. A one-question live development smoke run used this subset. The held-out benchmark awaits the 30 question reviews, 100 verifier decisions and separate five-question QASPER review.
