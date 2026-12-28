# College Policy Assistant (RAG)
**🚀 Live Demo:** [Try the chatbot](https://rag-chatbot-yev75fge7mvvf6r9scaxcv.streamlit.app/)
LangChain, Groq, Hugging Face embeddings, ChromaDB, Streamlit, RAGAS.

## Architecture
```mermaid
flowchart LR
  A[data/*.md] --> B[Load] --> C[Chunk] --> D[Embed] --> E[(ChromaDB)]
  Q[Question] --> F[Embed query] --> E
  E --> G[Top 6 reranked chunks] --> H[Prompt] --> I[Groq LLM] --> J[Streamlit]
```

## Setup (Windows PowerShell, Python 3.10 or 3.11)
```powershell
cd rag-chatbot
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env      # then paste your key from console.groq.com
# copy your college .md file into data\
python -m src.ingest
streamlit run app.py
pytest -q
python evaluate.py
```
If activation is blocked: `Set-ExecutionPolicy -Scope Process RemoteSigned`.

## Pipeline: what and why
| Step | What we do | Why |
|---|---|---|
| 1 Ingestion | `TextLoader` reads the markdown | Turns files into objects LangChain can process |
| 2 Chunking | Split by heading, then 450 tokens with 50 overlap | Small focused pieces retrieve better; overlap keeps a rule from being cut in half; 450 plus the heading is meant to fit the model's 512 limit |
| 3 Embedding | `bge-small-en-v1.5` (sentence-transformers) | Matches by meaning, not exact words; free and local |
| 4 Indexing | Persistent ChromaDB, cosine distance | Embed once, search fast, survives restarts |
| 5 Query | Embed question, retrieve diverse candidates, rerank, take top 6 | Sends relevant text while reducing duplicate or cross-programme context |
| 6 Augmented prompt | Context plus strict rules | Grounds the answer and reduces hallucination |
| 7 Generation | Groq `openai/gpt-oss-120b`, temperature 0 | Fast, free tier, consistent answers |
| 8 UI | Streamlit chat with sources | Easy to use and lets users verify answers |

## Evaluation
`evaluate.py` writes `eval/results.csv` and `eval/summary.json`. **Faithfulness**: are the answer's claims supported by the retrieved text? **Answer relevancy**: does the answer address the question? **Answer correctness**: does it agree with the reference answer? See `docs/evaluation.md`.

### Evaluation results
The latest run (12 questions, 26 December 2026) evaluated the current pipeline using `BAAI/bge-small-en-v1.5` embeddings, `openai/gpt-oss-120b` for generation, and `top_k = 6`:

| Metric | Mean score | Questions scored |
|---|---:|---:|
| Faithfulness | 0.869 | 12 of 12 |
| Answer relevancy | 0.769 | 12 of 12 |
| Answer correctness | 0.763 | 12 of 12 |

*Note: All 12 questions include one out-of-scope abstention test case ("Who won the last cricket world cup?"), which scores `0.0` on faithfulness and answer relevancy and `1.0` on answer correctness when the assistant correctly refuses to answer.*

## Limitations
- The reranker uses hand-written keyword rules tuned on the evaluation questions, so results on new questions may be weaker. A cross-encoder reranker is the next step.
- Each question is handled on its own, with no follow-up memory.
- Answers are only as current as the document.

## Troubleshooting
- Model error: check console.groq.com/docs/deprecations and change `GROQ_MODEL` in `.env`.
- Rate limit (429): wait and rerun; the free tier has per-minute and daily limits.
- Wrong sections retrieved: use clear `#` headings, then rerun ingest.
