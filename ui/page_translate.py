import streamlit as st
from features.translator import translate_text
from config import Config


def render_translate_page(config: Config):
    if "full_text" not in st.session_state:
        st.info("Please upload a PDF paper in the sidebar first.")
        return

    direction = st.radio("Translation Direction", ["en2zh", "zh2en"], horizontal=True,
                         format_func=lambda x: "English → Chinese" if x == "en2zh" else "Chinese → English")

    mode = st.radio("Mode", ["Full Paper", "Custom Text"], horizontal=True)

    if mode == "Full Paper":
        text_to_translate = st.session_state["full_text"]
        st.caption(f"Paper length: {len(text_to_translate)} characters")
    else:
        text_to_translate = st.text_area("Paste text to translate", height=200)

    if st.button("Translate", type="primary") and text_to_translate:
        with st.spinner("Translating..."):
            result = translate_text(text_to_translate, direction, config)
        st.session_state["translate_result"] = result

    if "translate_result" in st.session_state:
        st.markdown(st.session_state["translate_result"])
