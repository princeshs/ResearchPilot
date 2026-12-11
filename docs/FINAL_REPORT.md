# ResearchPilot final report

ResearchPilot generates comparative reports from scientific papers and lets readers inspect the source passages behind individual claims. The local application ingests arXiv papers and uploaded PDFs, preserves page references through Docling parsing and OCR, and combines dense search, BM25, and reranking in Qdrant. A LangGraph workflow drafts the report and audits its claims before the browser exports it as Markdown or PDF. The optional Neo4j path contributes source-grounded retrieval candidates. [Project proposal](../ResearchPilotProblemStatementandSolution.pdf) · [Architecture](ARCHITECTURE.md)

## Evaluation

The controlled run used a frozen corpus of 61 public arXiv papers and 5,495 chunks. Each of the five arms answered the same 30 held-out questions with Gemini Flash-Lite, the same thinking setting, and a five-chunk evidence budget. E1 used dense retrieval, E2 added BM25, E3 added cross-encoder reranking, E4 used the four-node workflow, and E5 added Neo4j graph candidates. A separate QASPER sample supplied five questions per applicable arm in E1–E4. The verifier classified 100 labeled claim–passage pairs. Estimates use 1,000 bootstrap resamples, with paired 95% intervals for between-arm differences. [Live benchmark](../experiments/results/controlled_flash_lite/e1_e5_benchmark.md) · [Per-question records](../experiments/results/controlled_flash_lite/e1_e5_benchmark.json)

| Proposal target | Result |
|---|---|
| E3 improves Recall@5 over E1 by at least 10 pp | **Missed.** Recall@5 fell by 4.44 pp, with a 95% interval of [−11.5, +1.6] pp. |
| E4 achieves faithfulness of at least 0.85 and gains at least 5 pp over E3 on faithfulness and citation precision | **Absolute target passed.** E4 faithfulness was 0.995 [0.985, 1.000]. **Both lift targets were missed.** The differences were +0.80 pp [−1.0, +2.9] for faithfulness and −0.50 pp [−8.8, +5.2] for citation precision. |
| E5 improves Recall@5 over E4 by at least 5 pp and stays under 90 s median latency | **Latency passed.** E5 took 18.62 s [17.66, 21.99]. **Recall lift was missed.** The difference was −0.56 pp [−8.0, +7.0]. |
| Verifier Macro-F1 reaches at least 0.80 | **Passed.** Macro-F1 was 0.922 [0.863, 0.962], with 92% accuracy. |

## Conclusion

ResearchPilot provides a working path from paper ingestion to a report with claim-level audits and page-linked citations. The evaluation supports the verifier target on the labeled set and shows that GraphRAG ran within the latency budget. All four paired intervals span zero, so this run did not establish a relative gain in the measured retrieval or report-quality outcomes. E4 exceeded the absolute faithfulness target, and E3 already scored 0.987, leaving little headroom for the specified five-point faithfulness gain.

These results describe this corpus, reviewed labels, and model configuration. The graph covers a curated subset of the corpus. The five-question QASPER sample supports a grounding check with limited generalizability. Some verifier pairs reuse claim templates, and report faithfulness and citation precision were scored by an LLM judge. [Full scorecard and reproduction commands](ROADMAP.md#final-scorecard)

## Demonstration

Ask **Compare the architecture and training objectives of BERT and T5.** Follow the agent progress in the browser, expand **Claim Audit & Sources**, and open an arXiv citation at its linked PDF page. Show the claim status and supporting chunk ID, then select **Markdown** and **Print / Save PDF**. [Local setup](../README.md#4-start-backend--frontend-2-command-startup)

The live release demo ran from a clean source snapshot of revision `2e3d99f` against an isolated BERT/T5 index. The citation to `1810.04805::p1::c0001` matched BERT PDF page 1. Both exports retained claim statuses, the inspected chunk ID, and its source page. [Markdown export](../experiments/results/release_demo/final_revision/researchpilot-report.md) · [PDF export](../experiments/results/release_demo/final_revision/researchpilot-report.pdf) · [Citation record](../experiments/results/release_demo/final_revision/citation-check.json)
