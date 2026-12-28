"""Step 8: chat UI.  Run: streamlit run app.py"""
import streamlit as st
from src import config
from src.rag import RagBot
from src.ingest import build_index

st.set_page_config(page_title="College Policy Assistant", page_icon="🎓", layout="wide")
st.title("🎓 College Policy Assistant")


@st.cache_resource          # runs once when the server starts
def get_bot():
    build_index()           # create the index from data/*.md
    return RagBot()

def show(message):
    with st.chat_message(message["role"]):
        st.markdown(message["text"])
        for d in message.get("sources", []):
            source = d.metadata.get("source", "college guide")
            with st.expander(f"Source: {d.metadata.get('section', source)}"):
                st.caption(source)
                st.text(d.page_content)


history = st.session_state.setdefault("history", [])

with st.sidebar:
    st.subheader("Chat")
    st.caption(f"Model: {config.GROQ_MODEL}")
    st.caption(f"Retrieval: top {config.TOP_K} of {config.RETRIEVAL_FETCH_K} candidates")
    if st.button("Clear conversation", use_container_width=True):
        history.clear()
        st.rerun()

for m in history:
    show(m)

if question := st.chat_input("Ask about attendance, exams, fees..."):
    history.append({"role": "user", "text": question})
    show(history[-1])
    try:
        answer, docs = get_bot().ask(question)
        history.append({"role": "assistant", "text": answer, "sources": docs})
        show(history[-1])
    except ValueError as e:
        st.error(str(e))
    except RuntimeError as e:
        st.error(f"The chatbot is not ready: {e}")
    except Exception:
        st.error("Could not answer because the model or document index is unavailable. Please try again.")
