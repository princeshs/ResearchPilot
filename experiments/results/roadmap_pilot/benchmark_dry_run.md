# ResearchPilot Controlled Benchmark Report (Ablations and Verifier)

- **Dataset**: `data/eval/test_questions.json`
- **Qdrant Collection**: `researchpilot_chunks`
- **Fixed Generator**: `gemini-4-hydrogen (dry-run)`
- **Judge Model**: `heuristic-dry-run`
- **Protocol**: `6872eee405fedb527d498993925d76cf795e5c0d14e4fb184aed7f50a0ad3362`
- **Dry run**: `True`
- **Thinking setting / evidence budget**: `MEDIUM` / 5 chunks
- **Bootstrap Resamples**: `1000` (95% CI)

## 1. Multi-Paper Benchmark

| Arm | Mode / Orchestration | N | Recall@5 (95% CI) | Precision@5 (95% CI) | MRR (95% CI) | Faithfulness (95% CI) | Answer Relevancy (95% CI) | Citation Precision (95% CI) | Median Latency |
|---|---|---:|---|---|---|---|---|---|---:|
| **E1** | `vector_only` / `single_call` | 2 | 0.750 [0.500, 1.000] | 0.300 [0.200, 0.400] | 1.000 [1.000, 1.000] | 0.681 [0.652, 0.711] | 0.197 [0.179, 0.214] | 1.000 [1.000, 1.000] | 0.142 [0.016, 0.268]s |
| **E2** | `hybrid` / `single_call` | 2 | 0.750 [0.500, 1.000] | 0.300 [0.200, 0.400] | 0.750 [0.500, 1.000] | 0.676 [0.658, 0.694] | 0.197 [0.179, 0.214] | 1.000 [1.000, 1.000] | 0.297 [0.264, 0.330]s |
| **E3** | `hybrid_rerank` / `single_call` | 2 | 0.750 [0.500, 1.000] | 0.300 [0.200, 0.400] | 1.000 [1.000, 1.000] | 0.649 [0.576, 0.722] | 0.197 [0.179, 0.214] | 1.000 [1.000, 1.000] | 3.252 [3.080, 3.423]s |
| **E4** | `hybrid_rerank` / `langgraph_4node` | 2 | 0.750 [0.500, 1.000] | 0.300 [0.200, 0.400] | 1.000 [1.000, 1.000] | 0.028 [0.000, 0.056] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 3.135 [3.002, 3.267]s |
| **E5** | `hybrid_rerank` / `langgraph_4node` | 2 | 0.750 [0.500, 1.000] | 0.300 [0.200, 0.400] | 1.000 [1.000, 1.000] | 0.028 [0.000, 0.056] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 4.583 [4.439, 4.727]s |

## Paired differences

| Comparison | Estimate and 95% CI |
|---|---|
| E3-E1 recall_at_5 | 0.000 [0.000, 0.000] |
| E4-E3 faithfulness | -0.621 [-0.722, -0.520] |
| E4-E3 citation_precision | -1.000 [-1.000, -1.000] |
| E5-E4 recall_at_5 | 0.000 [0.000, 0.000] |

## Abstention cases

| Arm | Withheld answer | Annotated abstention cases |
|---|---:|---:|
| E1 | 0 | 0 |
| E2 | 0 | 0 |
| E3 | 0 | 0 |
| E4 | 0 | 0 |
| E5 | 0 | 0 |

## 2. Single-Paper Grounding

| Arm | N | Recall@5 | MRR | Faithfulness | Citation Precision | Median Latency |
|---|---:|---:|---:|---:|---:|---:|
| **E1** | 2 | 1.000 | 1.000 | 0.860 | 1.000 | 0.11s |
| **E2** | 2 | 1.000 | 1.000 | 0.845 | 1.000 | 0.10s |
| **E3** | 2 | 1.000 | 1.000 | 0.852 | 1.000 | 2.98s |
| **E4** | 2 | 1.000 | 1.000 | 0.056 | 0.000 | 2.80s |

## 3. Post-Draft Verifier Reliability

- **Verifier Model**: `heuristic-dry-run`
- **Pairs Evaluated**: `8`
- **Macro-F1**: `0.2500` | **Accuracy**: `0.2500`

### Per-Class Metrics
| Status | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Supported | 0.5000 | 0.5000 | 0.5000 | 2 |
| Partially Supported | 0.0000 | 0.0000 | 0.0000 | 2 |
| Unsupported | 0.5000 | 0.5000 | 0.5000 | 2 |
| Contradicted | 0.0000 | 0.0000 | 0.0000 | 2 |

Macro-F1 95% interval 0.250 [0.000, 0.417]

### 4x4 Confusion Matrix (Rows = Gold, Cols = Predicted)
| Gold \ Pred | Supported | Partially Supported | Unsupported | Contradicted |
|---|---:|---:|---:|---:|
| **Supported** | 1 | 1 | 0 | 0 |
| **Partially Supported** | 1 | 0 | 1 | 0 |
| **Unsupported** | 0 | 1 | 1 | 0 |
| **Contradicted** | 0 | 2 | 0 | 0 |

This dry run uses stub answers and heuristic judging. Retrieval may use paper-level labels when reviewed chunk IDs are absent. The dry run checks benchmark execution.

## 4. Pre-Registered Target Checks

| Criterion | Target | Observed | Status |
|---|---|---|---|
| Controlled targets | — | — | Not scored for this run |
