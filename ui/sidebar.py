from __future__ import annotations

import io
import streamlit as st
from config import Config
from core.pdf_parser import parse_pdf
from core.chunker import split_text
from core.embeddings import get_embeddings
from core.vector_store import VectorStore
from core.retriever import Retriever



def render_sidebar() -> Config | None:
    """Render sidebar: API key, PDF upload, model selection. Returns Config or None."""
    st.sidebar.title("PaperAssistant")
    st.sidebar.caption("Intelligent Research Paper Agent")

    config = Config()

    api_key = st.sidebar.text_input(
        "Dashscope API Key",
        value=config.openai_api_key,
        type="password",
        help="Enter your OpenAI API key, or set OPENAI_API_KEY in .env",
    )
    base_url = st.sidebar.text_input(
        "API Base URL",
        value=config.openai_base_url,
        help="For proxy or compatible APIs",
    )
    model = st.sidebar.selectbox(
        "Chat Model",
        ["qwen3.6-flash", "qwen-max", "qwen-turbo"],
        index=0,
    )
    config.openai_api_key = api_key
    config.openai_base_url = base_url
    config.chat_model = model

    if not api_key:
        st.sidebar.warning("Please enter your API Key to get started.")
        return None

    st.sidebar.divider()
    uploaded = st.sidebar.file_uploader("Upload PDF Paper", type=["pdf"])

    if uploaded is not None and uploaded.name != st.session_state.get("_last_uploaded_name"):
        _process_pdf(uploaded, config)
        st.session_state["_last_uploaded_name"] = uploaded.name

    if "chunks" in st.session_state:
        n = len(st.session_state["chunks"])
        st.sidebar.success(f"Paper loaded: {n} chunks indexed")
    else:
        st.sidebar.info("Upload a PDF to begin.")

    return config


def _process_pdf(uploaded_file, config: Config):
    with st.sidebar.status("Processing PDF...", expanded=True) as status:
        st.write("Extracting text...")
        file_bytes = io.BytesIO(uploaded_file.read())
        pages = parse_pdf(file_bytes)
        st.session_state["pages"] = pages

        st.write("Splitting into chunks...")
        chunks = split_text(pages, config.chunk_size, config.chunk_overlap)
        st.session_state["chunks"] = chunks

        st.write(f"Generating embeddings for {len(chunks)} chunks...")
        texts = [c.text for c in chunks]
        embeddings = get_embeddings(texts, config.openai_api_key, config.openai_base_url, config.embedding_model)

        st.write("Building vector index...")
        vs = VectorStore(dimension=embeddings.shape[1])
        vs.build_index(chunks, embeddings)
        st.session_state["vector_store"] = vs
        st.session_state["retriever"] = Retriever(vs, config)

        full_text = "\n\n".join(p["text"] for p in pages if p["text"])
        st.session_state["full_text"] = full_text

        st.session_state["chat_history"] = []

        status.update(label="PDF processed!", state="complete")
