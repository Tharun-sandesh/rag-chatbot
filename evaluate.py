"""RAGAS faithfulness and answer relevancy.  Run: python evaluate.py"""
import csv
from datetime import datetime, timezone
import json
from langchain_groq import ChatGroq
from ragas import EvaluationDataset, RunConfig, evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import AnswerCorrectness, Faithfulness, ResponseRelevancy
from src import config
from src.ingest import get_embeddings
from src.rag import RagBot

bot = RagBot()
with open(config.ROOT / "eval" / "questions.csv", encoding="utf-8") as f:
    evaluation_questions = list(csv.DictReader(f))

rows = []
for item in evaluation_questions:
    q = item["question"]
    answer, docs = bot.ask(q)
    rows.append({"user_input": q, "response": answer,
                 "retrieved_contexts": [d.page_content for d in docs],
                 "reference": item.get("reference", "")})

result = evaluate(
    EvaluationDataset.from_list(rows),
    # strictness=1 because Groq returns one completion per request
    metrics=[
        Faithfulness(),
        ResponseRelevancy(strictness=1),
        AnswerCorrectness(),
    ],
    llm=LangchainLLMWrapper(ChatGroq(
        model=config.GROQ_MODEL,
        temperature=0,
        max_tokens=4096,
        max_retries=10,
    )),
    embeddings=LangchainEmbeddingsWrapper(get_embeddings()),
    run_config=RunConfig(max_workers=1, timeout=300),   # respect free-tier limits
)
table = result.to_pandas()
table.to_csv(config.ROOT / "eval" / "results.csv", index=False)
print(table[["user_input", "faithfulness", "answer_relevancy", "answer_correctness"]])
metric_columns = ["faithfulness", "answer_relevancy", "answer_correctness"]
means = table[metric_columns].mean()
print(means)

summary = {
    "run_at_utc": datetime.now(timezone.utc).isoformat(),
    "question_count": len(table),
    "embedding_model": config.EMBED_MODEL,
    "generation_model": config.GROQ_MODEL,
    "top_k": config.TOP_K,
    "faithfulness": float(means["faithfulness"]),
    "answer_relevancy": float(means["answer_relevancy"]),
    "answer_correctness": float(means["answer_correctness"]),
    # NaN values are left out of the means, so record how many were scored.
    "scored_counts": {m: int(table[m].count()) for m in metric_columns},
}
with open(config.ROOT / "eval" / "summary.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2)
