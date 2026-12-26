# Demo Script (about 5 minutes)
1. State the problem and show the college document in `data/`.
2. Show the architecture diagram in the README.
3. Run `python -m src.ingest` and point out the chunk count.
4. Run `streamlit run app.py`. Ask an attendance question and open the source.
5. Ask an exam or fee question and check it against the document.
6. Ask "Who won the last cricket world cup?" to show the refusal.
7. Show `eval/results.csv`. The saved run, made before the latest ranking and data changes, scored 1.000 faithfulness (9 of 11 questions scored), 0.831 answer relevancy and 0.714 answer correctness (9 of 11). Explain the missing and low scores rather than hiding them.
8. Close with limitations and next steps (chat memory, PDF loading, a cross-encoder reranker).
