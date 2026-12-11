# ResearchPilot Controlled Benchmark Report (Ablations and Verifier)

- **Dataset**: `experiments/results/frozen_inputs/test_questions.json`
- **Qdrant Collection**: `researchpilot_chunks`
- **Fixed Generator**: `gemini-3.5-flash-lite (dry-run)`
- **Judge Model**: `heuristic-dry-run`
- **Protocol**: `dd635b0c9908db920047fa4fe9c41c780ec8c5b741088674d18a305986398931`
- **Dry run**: `True`
- **Thinking setting / evidence budget**: `MEDIUM` / 5 chunks
- **Bootstrap Resamples**: `1000` (95% CI)

## 1. Multi-Paper Benchmark

| Arm | Mode / Orchestration | N | Recall@5 (95% CI) | Precision@5 (95% CI) | MRR (95% CI) | Faithfulness (95% CI) | Answer Relevancy (95% CI) | Citation Precision (95% CI) | Median Latency |
|---|---|---:|---|---|---|---|---|---|---:|
| **E1** | `vector_only` / `single_call` | 2 | 0.333 [0.000, 0.667] | 0.200 [0.000, 0.400] | 0.500 [0.000, 1.000] | 0.681 [0.652, 0.711] | 0.208 [0.191, 0.226] | 1.000 [1.000, 1.000] | 0.095 [0.012, 0.177]s |
| **E2** | `hybrid` / `single_call` | 2 | 0.333 [0.000, 0.667] | 0.200 [0.000, 0.400] | 0.500 [0.000, 1.000] | 0.746 [0.658, 0.833] | 0.196 [0.167, 0.226] | 1.000 [1.000, 1.000] | 0.167 [0.147, 0.187]s |
| **E3** | `hybrid_rerank` / `single_call` | 2 | 0.333 [0.000, 0.667] | 0.200 [0.000, 0.400] | 0.500 [0.000, 1.000] | 0.705 [0.576, 0.833] | 0.196 [0.167, 0.226] | 1.000 [1.000, 1.000] | 2.241 [1.961, 2.521]s |
| **E4** | `hybrid_rerank` / `langgraph_4node` | 2 | 0.333 [0.000, 0.667] | 0.200 [0.000, 0.400] | 0.500 [0.000, 1.000] | 0.028 [0.000, 0.056] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 3.337 [3.177, 3.498]s |
| **E5** | `hybrid_rerank` / `langgraph_4node` | 2 | 0.333 [0.000, 0.667] | 0.200 [0.000, 0.400] | 0.500 [0.000, 1.000] | 0.028 [0.000, 0.056] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 4.969 [4.936, 5.002]s |

## Paired differences

| Comparison | Estimate and 95% CI |
|---|---|
| E3-E1 recall_at_5 | 0.000 [0.000, 0.000] |
| E4-E3 faithfulness | -0.677 [-0.833, -0.520] |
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
| **E1** | 2 | 0.500 | 0.500 | 0.860 | 1.000 | 0.11s |
| **E2** | 2 | 0.500 | 0.500 | 0.845 | 1.000 | 0.10s |
| **E3** | 2 | 0.500 | 0.500 | 0.852 | 1.000 | 2.95s |
| **E4** | 2 | 0.500 | 0.500 | 0.056 | 0.000 | 2.88s |

## 3. Post-Draft Verifier Reliability

- **Verifier Model**: `heuristic-dry-run`
- **Pairs Evaluated**: `8`
- **Macro-F1**: `0.6667` | **Accuracy**: `0.7500`

### Per-Class Metrics
| Status | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Supported | 1.0000 | 1.0000 | 1.0000 | 2 |
| Partially Supported | 0.5000 | 1.0000 | 0.6667 | 2 |
| Unsupported | 1.0000 | 1.0000 | 1.0000 | 2 |
| Contradicted | 0.0000 | 0.0000 | 0.0000 | 2 |

Macro-F1 95% interval 0.667 [0.667, 0.667]

### 4x4 Confusion Matrix (Rows = Gold, Cols = Predicted)
| Gold \ Pred | Supported | Partially Supported | Unsupported | Contradicted |
|---|---:|---:|---:|---:|
| **Supported** | 2 | 0 | 0 | 0 |
| **Partially Supported** | 0 | 2 | 0 | 0 |
| **Unsupported** | 0 | 0 | 2 | 0 |
| **Contradicted** | 0 | 2 | 0 | 0 |

This dry run uses stub answers and heuristic judging. Retrieval may use paper-level labels when reviewed chunk IDs are absent. The dry run checks benchmark execution.

## 4. Pre-Registered Target Checks

| Criterion | Target | Observed | Status |
|---|---|---|---|
| Controlled targets | — | — | Not scored for this run |
