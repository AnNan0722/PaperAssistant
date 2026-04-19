import streamlit as st
from features.extractor import extract_info, AVAILABLE_FIELDS
from config import Config


def render_extract_page(config: Config):
    if "full_text" not in st.session_state:
        st.info("Please upload a PDF paper in the sidebar first.")
        return

    selected = st.multiselect("Select fields to extract", AVAILABLE_FIELDS, default=AVAILABLE_FIELDS[:4])

    if st.button("Extract Information", type="primary") and selected:
        with st.spinner("Extracting key information..."):
            result = extract_info(st.session_state["full_text"], selected, config)
        st.session_state["extract_result"] = result

    if "extract_result" in st.session_state:
        st.markdown(st.session_state["extract_result"])
