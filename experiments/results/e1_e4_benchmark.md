# ResearchPilot Controlled Benchmark Report (E1–E4 & Verifier)

- **Dataset**: `/home/prince/Desktop/Projects/ResearchPilot/data/eval/test_questions.json`
- **Qdrant Collection**: `researchpilot_chunks`
- **Fixed Generator (E1–E4)**: `gemini-3.6-flash (dry-run)`
- **Judge Model**: `heuristic-dry-run`
- **Bootstrap Resamples**: `1000` (95% CI)

## 1. Multi-Paper Benchmark (E1–E4)

| Arm | Mode / Orchestration | N | Recall@5 (95% CI) | Precision@5 (95% CI) | MRR (95% CI) | Faithfulness (95% CI) | Answer Relevancy (95% CI) | Citation Precision (95% CI) | Median Latency |
|---|---|---:|---|---|---|---|---|---|---:|
| **E1** | `vector_only` / `single_call` | 3 | 0.833 [0.500, 1.000] | 0.933 [0.800, 1.000] | 1.000 [1.000, 1.000] | 0.752 [0.684, 0.833] | 0.214 [0.179, 0.250] | 1.000 [1.000, 1.000] | 0.01s |
| **E2** | `hybrid` / `single_call` | 3 | 0.833 [0.500, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.731 [0.674, 0.833] | 0.214 [0.179, 0.250] | 1.000 [1.000, 1.000] | 0.01s |
| **E3** | `hybrid_rerank` / `single_call` | 3 | 1.000 [1.000, 1.000] | 0.867 [0.600, 1.000] | 1.000 [1.000, 1.000] | 0.687 [0.613, 0.756] | 0.212 [0.208, 0.214] | 1.000 [1.000, 1.000] | 2.06s |
| **E4** | `hybrid_rerank` / `langgraph_4node` | 3 | 1.000 [1.000, 1.000] | 0.867 [0.600, 1.000] | 1.000 [1.000, 1.000] | 0.018 [0.000, 0.056] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 1.94s |

## 2. Single-Paper Grounding (QASPER Sample)

| Arm | N | Recall@5 | MRR | Faithfulness | Citation Precision | Median Latency |
|---|---:|---:|---:|---:|---:|---:|
| **E1** | 3 | 1.000 | 0.833 | 0.756 | 1.000 | 0.01s |
| **E2** | 3 | 1.000 | 1.000 | 0.724 | 1.000 | 0.02s |
| **E3** | 3 | 1.000 | 1.000 | 0.672 | 1.000 | 1.88s |
| **E4** | 3 | 1.000 | 1.000 | 0.000 | 0.000 | 1.86s |

## 3. Post-Draft Verifier Reliability

- **Verifier Model**: `heuristic-dry-run`
- **Pairs Evaluated**: `12`
- **Macro-F1**: `0.3056` | **Accuracy**: `0.3333`

### Per-Class Metrics
| Status | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Supported | 0.3333 | 0.3333 | 0.3333 | 3 |
| Partially Supported | 0.1667 | 0.3333 | 0.2222 | 3 |
| Unsupported | 0.6667 | 0.6667 | 0.6667 | 3 |
| Contradicted | 0.0000 | 0.0000 | 0.0000 | 3 |

### 4x4 Confusion Matrix (Rows = Gold, Cols = Predicted)
| Gold \ Pred | Supported | Partially Supported | Unsupported | Contradicted |
|---|---:|---:|---:|---:|
| **Supported** | 1 | 2 | 0 | 0 |
| **Partially Supported** | 1 | 1 | 1 | 0 |
| **Unsupported** | 0 | 1 | 2 | 0 |
| **Contradicted** | 1 | 2 | 0 | 0 |

## 4. Pre-Registered Target Checks

| Criterion | Target | Observed | Status |
|---|---|---|---|
| Hybrid + Rerank Recall@5 Lift | E3 improves Recall@5 by >= +0.10 (+10 pp) over E1 | +0.1667 (0.8333 -> 1.0000) | **PASS** |
| Multi-Agent Faithfulness | E4 achieves Faithfulness >= 0.85 | 0.0185 [95% CI: 0.0000, 0.0556] | **FAIL** |
| End-to-End Median Latency | E4 median latency < 90.0s | 1.944s | **PASS** |
| Multi-Agent Lift vs Single-Call E3 | E4 beats E3 by >= +0.05 on Faithfulness and Citation Precision | Faithfulness -0.6686, Citation Precision -1.0000 | **FAIL** |
| Verifier Reliability (Macro-F1) | Verifier Macro-F1 >= 0.80 across 4 statuses | 0.3056 (n=12) | **FAIL** |
