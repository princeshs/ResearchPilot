# ResearchPilot Controlled Benchmark Report (Ablations and Verifier)

- **Dataset**: `experiments/results/frozen_inputs/test_questions.json`
- **Qdrant Collection**: `researchpilot_chunks`
- **Fixed Generator**: `gemini-3.5-flash-lite`
- **Judge Model**: `gemini-3.5-flash-lite`
- **Protocol**: `df741fec309c8925b3af39c55baaf1fd4a8ca847260e25796e016e79955a34aa`
- **Dry run**: `False`
- **Thinking setting / evidence budget**: `MEDIUM` / 5 chunks
- **Bootstrap Resamples**: `1000` (95% CI)

## 1. Multi-Paper Benchmark

| Arm | Mode / Orchestration | N | Recall@5 (95% CI) | Precision@5 (95% CI) | MRR (95% CI) | Faithfulness (95% CI) | Answer Relevancy (95% CI) | Citation Precision (95% CI) | Median Latency |
|---|---|---:|---|---|---|---|---|---|---:|
| **E1** | `vector_only` / `single_call` | 30 | 0.258 [0.175, 0.353] | 0.193 [0.133, 0.253] | 0.387 [0.259, 0.517] | 0.982 [0.960, 0.998] | 0.827 [0.725, 0.918] | 0.961 [0.924, 0.990] | 7.085 [6.000, 8.857]s |
| **E2** | `hybrid` / `single_call` | 30 | 0.277 [0.198, 0.365] | 0.207 [0.153, 0.260] | 0.412 [0.285, 0.534] | 0.992 [0.985, 0.998] | 0.938 [0.865, 0.987] | 0.980 [0.964, 0.993] | 7.665 [6.871, 8.311]s |
| **E3** | `hybrid_rerank` / `single_call` | 30 | 0.214 [0.137, 0.298] | 0.160 [0.107, 0.213] | 0.396 [0.257, 0.541] | 0.987 [0.970, 1.000] | 0.933 [0.887, 0.975] | 0.968 [0.942, 0.992] | 7.489 [6.906, 8.224]s |
| **E4** | `hybrid_rerank` / `langgraph_4node` | 30 | 0.236 [0.169, 0.308] | 0.193 [0.140, 0.247] | 0.472 [0.342, 0.611] | 0.995 [0.985, 1.000] | 0.885 [0.808, 0.957] | 0.963 [0.893, 1.000] | 18.518 [16.240, 22.706]s |
| **E5** | `hybrid_rerank` / `langgraph_4node` | 30 | 0.231 [0.152, 0.314] | 0.187 [0.127, 0.253] | 0.418 [0.280, 0.557] | 0.995 [0.985, 1.000] | 0.900 [0.827, 0.962] | 0.994 [0.983, 1.000] | 18.620 [17.662, 21.994]s |

## Paired differences

| Comparison | Estimate and 95% CI |
|---|---|
| E3-E1 recall_at_5 | -0.044 [-0.115, 0.016] |
| E4-E3 faithfulness | 0.008 [-0.010, 0.029] |
| E4-E3 citation_precision | -0.005 [-0.088, 0.052] |
| E5-E4 recall_at_5 | -0.006 [-0.080, 0.070] |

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
| **E1** | 5 | 0.750 | 0.700 | 1.000 | 1.000 | 4.86s |
| **E2** | 5 | 0.650 | 0.650 | 0.970 | 0.980 | 6.74s |
| **E3** | 5 | 0.400 | 0.600 | 0.970 | 0.970 | 5.62s |
| **E4** | 5 | 0.400 | 0.500 | 0.900 | 0.920 | 13.02s |

## 3. Post-Draft Verifier Reliability

- **Verifier Model**: `gemini-3.5-flash-lite`
- **Pairs Evaluated**: `100`
- **Macro-F1**: `0.9218` | **Accuracy**: `0.9200`

### Per-Class Metrics
| Status | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Supported | 1.0000 | 1.0000 | 1.0000 | 25 |
| Partially Supported | 0.7931 | 1.0000 | 0.8846 | 23 |
| Unsupported | 0.9565 | 0.9565 | 0.9565 | 23 |
| Contradicted | 0.9565 | 0.7586 | 0.8462 | 29 |

Macro-F1 95% interval 0.922 [0.863, 0.962]

### 4x4 Confusion Matrix (Rows = Gold, Cols = Predicted)
| Gold \ Pred | Supported | Partially Supported | Unsupported | Contradicted |
|---|---:|---:|---:|---:|
| **Supported** | 25 | 0 | 0 | 0 |
| **Partially Supported** | 0 | 23 | 0 | 0 |
| **Unsupported** | 0 | 0 | 22 | 1 |
| **Contradicted** | 0 | 6 | 1 | 22 |

## 4. Pre-Registered Target Checks

| Criterion | Target | Observed | Status |
|---|---|---|---|
| Hybrid + Rerank Recall@5 Lift | E3 improves Recall@5 by >= +0.10 (+10 pp) over E1 | -0.0444 (0.2583 -> 0.2139) | **FAIL** |
| Multi-Agent Faithfulness | E4 achieves Faithfulness >= 0.85 | 0.9950 [95% CI: 0.9850, 1.0000] | **PASS** |
| Multi-Agent Lift vs Single-Call E3 | E4 beats E3 by >= +0.05 on Faithfulness and Citation Precision | Faithfulness +0.0080, Citation Precision -0.0050 | **FAIL** |
| Verifier Reliability (Macro-F1) | Verifier Macro-F1 >= 0.80 across 4 statuses | 0.9218 (n=100) | **PASS** |
| GraphRAG cross-paper lift and latency | E5 improves Recall@5 by at least 0.05 with median latency below 90 seconds | Recall@5 -0.0056, median latency 18.620s | **FAIL** |
