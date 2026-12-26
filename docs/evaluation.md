# Evaluation Methodology

The project uses RAGAS to evaluate the same set of 12 fixed questions (one of them out of scope) from
`eval/questions.csv`.

## Metrics

- **Faithfulness:** whether response claims are supported by retrieved context.
- **Answer relevancy:** whether the response directly addresses the question.
- **Answer correctness:** agreement with the reference answer in the evaluation
  data, combining factual and semantic correctness.

## Reproducibility

Each evaluation run should record:

- UTC timestamp
- Question count
- Embedding model
- Generation model
- Retrieval TOP_K and MMR settings
- Mean faithfulness, answer relevancy, and answer correctness

Per-question responses are stored in `eval/results.csv`. Aggregate run metadata
is stored in `eval/summary.json`.

## Interpretation

A low score should lead to retrieval or document-quality analysis rather than
being hidden or discarded. The following are treated as separate checks:

1. Was the correct document section retrieved?
2. Was the answer grounded only in that section?
3. Did the response match the reference while distinguishing programme,
   category, year, and campus rules?

## Saved run

The saved run (11 questions, 23 December 2026) was made **before** the ranking code and the data file were last changed, so it does not describe the current version.

| Metric | Mean score | Questions scored |
|---|---:|---:|
| Faithfulness | 1.000 | 9 of 11 |
| Answer relevancy | 0.831 | 11 of 11 |
| Answer correctness | 0.714 | 9 of 11 |

The B.Tech admission and branch change questions have no faithfulness or correctness score (`NaN`). The question set now has 12 questions, including one out-of-scope question, which may score low on relevancy when the bot correctly refuses.
