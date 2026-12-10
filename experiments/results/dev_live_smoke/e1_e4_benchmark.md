# ResearchPilot Controlled Benchmark Report (Ablations and Verifier)

- **Dataset**: `data/eval/dev_questions.json`
- **Qdrant Collection**: `researchpilot_chunks`
- **Fixed Generator**: `gemini-3.5-flash-lite`
- **Judge Model**: `gemini-3.5-flash-lite`
- **Protocol**: `89f974912a6d69fc0aa384b6c6b7b1ca06758ac88ac0c660ffda8543cfcd715a`
- **Dry run**: `False`
- **Thinking setting / evidence budget**: `MEDIUM` / 5 chunks
- **Bootstrap Resamples**: `1000` (95% CI)

## 1. Multi-Paper Benchmark

| Arm | Mode / Orchestration | N | Recall@5 (95% CI) | Precision@5 (95% CI) | MRR (95% CI) | Faithfulness (95% CI) | Answer Relevancy (95% CI) | Citation Precision (95% CI) | Median Latency |
|---|---|---:|---|---|---|---|---|---|---:|
| **E3** | `hybrid_rerank` / `single_call` | 1 | 0.500 [0.500, 0.500] | 0.200 [0.200, 0.200] | 0.333 [0.333, 0.333] | 0.950 [0.950, 0.950] | 1.000 [1.000, 1.000] | 0.850 [0.850, 0.850] | 16.540 [16.540, 16.540]s |

## Paired differences

| Comparison | Estimate and 95% CI |
|---|---|

## Abstention cases

| Arm | Withheld answer | Annotated abstention cases |
|---|---:|---:|
| E3 | 0 | 0 |

## 4. Pre-Registered Target Checks

| Criterion | Target | Observed | Status |
|---|---|---|---|
| Controlled targets | — | — | Not scored for this run |
