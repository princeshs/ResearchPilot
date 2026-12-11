# ResearchPilot Controlled Benchmark Report (Ablations and Verifier)

- **Dataset**: `experiments/results/frozen_inputs/test_questions.json`
- **Qdrant Collection**: `researchpilot_chunks`
- **Fixed Generator**: `gemini-3.5-flash-lite (dry-run)`
- **Judge Model**: `heuristic-dry-run`
- **Protocol**: `d056c5181a49dc0ad2f25f69e8e665295ba205dc42e508e02eb6d457eae25435`
- **Dry run**: `True`
- **Thinking setting / evidence budget**: `MEDIUM` / 5 chunks
- **Bootstrap Resamples**: `1000` (95% CI)

## 1. Multi-Paper Benchmark

| Arm | Mode / Orchestration | N | Recall@5 (95% CI) | Precision@5 (95% CI) | MRR (95% CI) | Faithfulness (95% CI) | Answer Relevancy (95% CI) | Citation Precision (95% CI) | Median Latency |
|---|---|---:|---|---|---|---|---|---|---:|
| **E1** | `vector_only` / `single_call` | 2 | 0.333 [0.000, 0.667] | 0.200 [0.000, 0.400] | 0.500 [0.000, 1.000] | 0.681 [0.652, 0.711] | 0.208 [0.191, 0.226] | 1.000 [1.000, 1.000] | 0.173 [0.015, 0.332]s |
| **E2** | `hybrid` / `single_call` | 2 | 0.333 [0.000, 0.667] | 0.200 [0.000, 0.400] | 0.500 [0.000, 1.000] | 0.746 [0.658, 0.833] | 0.196 [0.167, 0.226] | 1.000 [1.000, 1.000] | 0.267 [0.185, 0.349]s |
| **E3** | `hybrid_rerank` / `single_call` | 2 | 0.333 [0.000, 0.667] | 0.200 [0.000, 0.400] | 0.500 [0.000, 1.000] | 0.705 [0.576, 0.833] | 0.196 [0.167, 0.226] | 1.000 [1.000, 1.000] | 3.291 [2.996, 3.586]s |
| **E4** | `hybrid_rerank` / `langgraph_4node` | 2 | 0.333 [0.000, 0.667] | 0.200 [0.000, 0.400] | 0.500 [0.000, 1.000] | 0.024 [0.000, 0.048] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 3.021 [3.006, 3.035]s |
| **E5** | `hybrid_rerank` / `langgraph_4node` | 2 | 0.333 [0.000, 0.667] | 0.200 [0.000, 0.400] | 0.500 [0.000, 1.000] | 0.024 [0.000, 0.048] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 4.838 [4.786, 4.890]s |

## Paired differences

| Comparison | Estimate and 95% CI |
|---|---|
| E3-E1 recall_at_5 | 0.000 [0.000, 0.000] |
| E4-E3 faithfulness | -0.681 [-0.833, -0.528] |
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
| **E1** | 2 | 0.500 | 0.500 | 0.860 | 1.000 | 0.13s |
| **E2** | 2 | 0.500 | 0.500 | 0.845 | 1.000 | 0.10s |
| **E3** | 2 | 0.500 | 0.500 | 0.852 | 1.000 | 2.72s |
| **E4** | 2 | 0.500 | 0.500 | 0.050 | 0.000 | 2.68s |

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
