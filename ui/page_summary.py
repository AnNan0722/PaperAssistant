import streamlit as st
from features.summarizer import summarize_paper
from config import Config


def render_summary_page(config: Config):
    if "full_text" not in st.session_state:
        st.info("Please upload a PDF paper in the sidebar first.")
        return

    if st.button("Generate Summary", type="primary"):
        with st.spinner("Generating structured summary..."):
            summary = summarize_paper(st.session_state["full_text"], config)
        st.session_state["summary_result"] = summary

    if "summary_result" in st.session_state:
        st.markdown(st.session_state["summary_result"])
