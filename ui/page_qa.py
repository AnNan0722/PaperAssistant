import streamlit as st
from features.qa import answer_question
from config import Config


def render_qa_page(config: Config):
    if "retriever" not in st.session_state:
        st.info("Please upload a PDF paper in the sidebar first.")
        return

    if "chat_history" not in st.session_state:
        st.session_state["chat_history"] = []

    for msg in st.session_state["chat_history"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    query = st.chat_input("Ask a question about the paper...")
    if query:
        st.session_state["chat_history"].append({"role": "user", "content": query})
        with st.chat_message("user"):
            st.markdown(query)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                result = answer_question(query, st.session_state["retriever"], config)
            st.markdown(result["answer"])

            if result["sources"]:
                with st.expander("References"):
                    for src in result["sources"]:
                        st.caption(f"Page {src['page_num']} (score: {src['score']:.3f})")
                        st.text(src["text"])

        st.session_state["chat_history"].append({"role": "assistant", "content": result["answer"]})
