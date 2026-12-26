"""Steps 1-4: load, chunk, embed, index.  Run: python -m src.ingest"""
import re
from langchain_chroma import Chroma
from langchain_community.document_loaders import TextLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter
from transformers import AutoTokenizer
from src import config


def get_embeddings():
    # Normalised vectors make cosine similarity meaningful.
    return HuggingFaceEmbeddings(model_name=config.EMBED_MODEL,
                                 encode_kwargs={"normalize_embeddings": True})


def load_documents():
    """Step 1: read every markdown file in data/."""
    docs = []
    for path in sorted(config.DATA_DIR.glob("*.md")):
        loaded = TextLoader(str(path), encoding="utf-8").load()
        for doc in loaded:
            doc.page_content = re.sub(r"\A---\s*.*?\s*---\s*", "", doc.page_content,
                                      count=1, flags=re.DOTALL)
        docs += loaded
    if not docs:
        raise SystemExit(f"No .md files found in {config.DATA_DIR}")
    return docs


def chunk_documents(docs):
    """Step 2: split by heading first, then by token count."""
    by_heading = MarkdownHeaderTextSplitter([("#", "h1"), ("##", "h2"), ("###", "h3")])
    by_tokens = RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
        AutoTokenizer.from_pretrained(config.EMBED_MODEL),
        chunk_size=config.CHUNK_SIZE, chunk_overlap=config.CHUNK_OVERLAP)
    chunks = []
    for doc in docs:
        name = doc.metadata["source"].replace("\\", "/").split("/")[-1]
        for section in by_heading.split_text(doc.page_content):
            title = " > ".join(section.metadata.values()) or "General"
            for piece in by_tokens.split_text(section.page_content):
                # The heading travels with the text so retrieval knows the topic.
                chunks.append(type(doc)(page_content=f"{title}\n{piece}",
                                        metadata={"source": name, "section": title}))
    return chunks


def build_index():
    """Steps 3-4: embed the chunks and store them in ChromaDB."""
    chunks = chunk_documents(load_documents())
    embeddings = get_embeddings()
    # Replace an existing collection, but leave a missing collection as a
    # normal first-run case.
    existing = Chroma(collection_name=config.COLLECTION,
                      persist_directory=str(config.DB_DIR),
                      embedding_function=embeddings)
    if existing.get(limit=1)["ids"]:
        existing.delete_collection()
    Chroma.from_documents(chunks, embeddings, collection_name=config.COLLECTION,
                          persist_directory=str(config.DB_DIR),
                          collection_metadata={"hnsw:space": "cosine"})
    print(f"Indexed {len(chunks)} chunks into {config.DB_DIR}")


if __name__ == "__main__":
    build_index()
