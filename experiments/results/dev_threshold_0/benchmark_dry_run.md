# ResearchPilot Controlled Benchmark Report (Ablations and Verifier)

- **Dataset**: `data/eval/dev_questions.json`
- **Qdrant Collection**: `researchpilot_chunks`
- **Fixed Generator**: `gemini-3.5-flash-lite (dry-run)`
- **Judge Model**: `heuristic-dry-run`
- **Protocol**: `d2d5f285a3f7548f829dde71509db6fdd84b1a7cf83f53aec750bbd47d6647aa`
- **Dry run**: `True`
- **Thinking setting / evidence budget**: `MEDIUM` / 5 chunks
- **Bootstrap Resamples**: `1000` (95% CI)

## 1. Multi-Paper Benchmark

| Arm | Mode / Orchestration | N | Recall@5 (95% CI) | Precision@5 (95% CI) | MRR (95% CI) | Faithfulness (95% CI) | Answer Relevancy (95% CI) | Citation Precision (95% CI) | Median Latency |
|---|---|---:|---|---|---|---|---|---|---:|
| **E3** | `hybrid_rerank` / `single_call` | 10 | 0.269 [0.102, 0.454] | 0.156 [0.067, 0.267] | 0.383 [0.111, 0.667] | 0.793 [0.741, 0.836] | 0.214 [0.150, 0.279] | 1.000 [1.000, 1.000] | 3.002 [2.813, 3.715]s |

## Paired differences

| Comparison | Estimate and 95% CI |
|---|---|

## Abstention cases

| Arm | Withheld answer | Annotated abstention cases |
|---|---:|---:|
| E3 | 1 | 1 |

This dry run uses stub answers and heuristic judging. Retrieval may use paper-level labels when reviewed chunk IDs are absent. The dry run checks benchmark execution.

## 4. Pre-Registered Target Checks

| Criterion | Target | Observed | Status |
|---|---|---|---|
| Controlled targets | — | — | Not scored for this run |
