import streamlit as st
from features.literature_review import generate_review
from config import Config


def render_review_page(config: Config):
    st.caption("Enter summaries of multiple papers to generate a literature review paragraph.")

    # TODO [OPTIMIZE]: 支持上传多个 PDF 自动提取摘要
    topic = st.text_input("Research Topic / Theme", placeholder="e.g., Vision Transformers for Image Classification")

    num_papers = st.number_input("Number of papers", min_value=1, max_value=10, value=2)

    papers = []
    for i in range(int(num_papers)):
        with st.expander(f"Paper {i + 1}", expanded=(i == 0)):
            title = st.text_input(f"Title", key=f"rev_title_{i}", placeholder="Paper title")
            summary = st.text_area(f"Summary", key=f"rev_summary_{i}", height=100,
                                   placeholder="Paste or type the paper's key findings")
            if title and summary:
                papers.append({"title": title, "summary": summary})

    if "summary_result" in st.session_state:
        st.info("Tip: You can copy the summary from the Summary tab as one of the paper summaries.")

    if st.button("Generate Literature Review", type="primary") and topic and len(papers) >= 1:
        with st.spinner("Generating literature review..."):
            result = generate_review(papers, topic, config)
        st.session_state["review_result"] = result

    if "review_result" in st.session_state:
        st.markdown(st.session_state["review_result"])
