"""Offline tests (no API key). Run: pytest -q"""
from langchain_core.documents import Document
from src.ingest import chunk_documents
from src.rag import PROMPT, REFUSAL, format_context, rank_documents

SAMPLE = Document(page_content="# Test\n## Section A\n" + "word " * 1200,
                  metadata={"source": "data/sample.md"})


def test_chunks_are_split_and_labelled():
    chunks = chunk_documents([SAMPLE])
    assert len(chunks) > 1
    assert all(c.metadata["section"] == "Test > Section A" for c in chunks)
    assert all(c.metadata["source"] == "sample.md" for c in chunks)


def test_prompt_has_context_and_refusal():
    context = format_context(chunk_documents([SAMPLE])[:1])
    text = str(PROMPT.invoke({"context": context, "question": "Q?"}))
    assert "Section A" in text and REFUSAL in text


def test_ranking_prefers_matching_programme_section():
    relevant = Document(
        page_content="M.Tech tuition and institute fee is Rs 78,000 per semester.",
        metadata={"section": "Fees and financial assistance > M.Tech fees"},
    )
    irrelevant = Document(
        page_content="B.Tech tuition and institute fee is Rs 132,000 per semester.",
        metadata={"section": "Fees and financial assistance > B.Tech fees"},
    )
    ranked = rank_documents(
        "What is the tuition and institute fee for M.Tech?",
        [irrelevant, relevant],
    )
    assert ranked[0].metadata["section"].startswith("Fees and financial assistance")
    assert "M.Tech" in ranked[0].page_content


def test_ranking_recovers_graduation_and_admission_sections():
    cgpa = Document(
        page_content="B.Tech graduation requires CGPA of at least 5.0.",
        metadata={"section": "Academic rules and curriculum sources > B.Tech graduation and grading"},
    )
    admission = Document(
        page_content="Take JEE Main and register for JoSAA counselling.",
        metadata={"section": "B.Tech admission"},
    )
    phd = Document(
        page_content="The Ph.D. spring call has a 27 December deadline.",
        metadata={"section": "Academic programmes > Ph.D. admission call"},
    )

    cgpa_ranked = rank_documents(
        "What is the minimum CGPA required to graduate from B.Tech?", [phd, admission, cgpa])
    admission_ranked = rank_documents(
        "How is admission to B.Tech at IIIT Ranchi done?", [phd, cgpa, admission])

    assert "graduation" in cgpa_ranked[0].metadata["section"].lower()
    assert admission_ranked[0].metadata["section"] == "B.Tech admission"


def test_ranking_matches_whole_words_only():
    coffee = Document(page_content="Coffee is served in the canteen.",
                      metadata={"section": "Coffee"})
    fees = Document(page_content="The hostel fee is paid each semester.",
                    metadata={"section": "Fees"})
    assert rank_documents("What is the fee?", [coffee, fees])[0] == fees


def test_ranking_ignores_stopwords_and_repetition():
    padded = Document(page_content="is to a of the " * 50,
                      metadata={"section": "Other"})
    library = Document(page_content="The library opens daily.",
                       metadata={"section": "Facilities"})
    assert rank_documents("Is there a library to use?", [padded, library])[0] == library
