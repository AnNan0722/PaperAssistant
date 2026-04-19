import streamlit as st
from ui.sidebar import render_sidebar
from ui.page_qa import render_qa_page
from ui.page_summary import render_summary_page
from ui.page_translate import render_translate_page
from ui.page_extract import render_extract_page
from ui.page_review import render_review_page

st.set_page_config(page_title="PaperAssistant", page_icon="📚", layout="wide")

config = render_sidebar()

if config is None:
    st.title("📚 PaperAssistant")
    st.markdown(
        "An intelligent research paper assistant powered by RAG.\n\n"
        "Enter your OpenAI API Key in the sidebar to get started."
    )
    st.stop()

tab_qa, tab_summary, tab_translate, tab_extract, tab_review = st.tabs(
    ["💬 Q&A", "📝 Summary", "🌐 Translate", "🔍 Extract", "📚 Literature Review"]
)

with tab_qa:
    render_qa_page(config)
with tab_summary:
    render_summary_page(config)
with tab_translate:
    render_translate_page(config)
with tab_extract:
    render_extract_page(config)
with tab_review:
    render_review_page(config)
