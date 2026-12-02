import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from groq import Groq
from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer

import chat
import embed_store

load_dotenv()

st.set_page_config(page_title="Red Hat 2019 Annual Report Q&A", layout="centered")


def get_config(key: str, default: str | None = None) -> str | None:
    value = os.getenv(key)
    if value:
        return value
    try:
        return st.secrets.get(key, default)
    except Exception:
        return default


@st.cache_resource(show_spinner="Loading model and vector index...")
def load_resources():
    db_path = Path(chat.DB_PATH)
    if not db_path.exists() or not (db_path / "collection" / chat.COLLECTION_NAME).exists():
        embed_store.main()

    embedding_model = SentenceTransformer(chat.EMBEDDING_MODEL)
    database = QdrantClient(path=chat.DB_PATH)
    return embedding_model, database


def get_groq_client() -> Groq | None:
    api_key = get_config("GROQ_API_KEY")
    if not api_key:
        return None
    return Groq(api_key=api_key)


st.title("Red Hat 2019 Annual Report")
st.caption("Ask questions answered strictly from the Fiscal 2019 Form 10-K / Annual Report.")

with st.sidebar:
    st.caption(f"Model: `{get_config('GROQ_MODEL', chat.MODEL_NAME)}`")
    st.caption(f"Embeddings: `{chat.EMBEDDING_MODEL}`")
    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()

groq_client = get_groq_client()
if not groq_client:
    st.error("GROQ_API_KEY is missing. Add it to .env or Streamlit secrets.")
    st.stop()

chat.MODEL_NAME = get_config("GROQ_MODEL", chat.MODEL_NAME)
embedding_model, database = load_resources()

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("Sources"):
                for src in msg["sources"]:
                    st.write(
                        f"Page {src['page']} | Chunk {src['chunk_id']} | Score {src['score']:.4f}"
                    )

prompt = st.chat_input("Ask a question about the report...")

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Searching and generating answer..."):
            context, results = chat.retrieve_context(prompt, embedding_model, database)
            if not results:
                answer = "No relevant information found in the document."
                sources = []
            else:
                answer = chat.generate_answer(prompt, context, groq_client)
                sources = [
                    {
                        "page": (r.payload or {}).get("page"),
                        "chunk_id": (r.payload or {}).get("chunk_id"),
                        "score": r.score,
                    }
                    for r in results
                ]

        st.markdown(answer)
        if sources:
            with st.expander("Sources"):
                for src in sources:
                    st.write(
                        f"Page {src['page']} | Chunk {src['chunk_id']} | Score {src['score']:.4f}"
                    )

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "sources": sources}
    )
