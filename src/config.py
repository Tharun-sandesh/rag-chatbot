"""All tunable settings in one place."""
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
DB_DIR = ROOT / "vector_store"
COLLECTION = "college_policies"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"   # reads up to 512 tokens
CHUNK_SIZE = 450                         # leaves room for the heading line
CHUNK_OVERLAP = 50
TOP_K = 6
RETRIEVAL_FETCH_K = 32
MMR_LAMBDA = 0.7
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
