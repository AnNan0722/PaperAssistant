import streamlit as st
from features.summarizer import summarize_map, summarize_reduce_stream, get_tokenizer
from config import Config


def render_summary_page(config: Config):
    if "full_text" not in st.session_state:
        st.info("Please upload a PDF paper in the sidebar first.")
        return

    if st.button("Generate Summary", type="primary"):
        enc = get_tokenizer(config.chat_model)
        tokens = enc.encode(st.session_state["full_text"])
        text = st.session_state["full_text"]

        if len(tokens) > 30000:
            chunks = st.session_state["chunks"]
            progress = st.empty()
            with st.status(f"Summarizing {len(chunks)} chunks...", expanded=True) as status:
                def on_progress(done, total):
                    progress.write(f"Processing chunk {done}/{total}...")

                text = summarize_map(chunks, config, on_progress=on_progress)
                progress.empty()
                status.update(label="Map complete, generating final summary...", state="running")

        stream = summarize_reduce_stream(text, config)
        result = st.write_stream(stream)
        st.session_state["summary_result"] = result

    if "summary_result" in st.session_state:
        st.markdown(st.session_state["summary_result"])
