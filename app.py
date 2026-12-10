import hashlib
import logging
import os

import streamlit as st
from google import genai
from google.genai import errors, types
from streamlit.errors import StreamlitSecretNotFoundError

from rag import (
    MAX_MB,
    MAX_PAGES,
    MAX_QUESTION,
    InputError,
    answer_question,
    build_index,
    validate_question,
)

logger = logging.getLogger(__name__)
DEFAULT_MODEL = "gemini-3.5-flash-lite"

st.set_page_config(page_title="Ask My Notes", page_icon="📘", layout="wide")

st.html("""
<style>
.stMainBlockContainer {max-width: 75rem; padding-top: 2.5rem;}
.hero {
  padding: clamp(1.4rem, 4vw, 3rem); border: 1px solid #365366;
  border-radius: 1.5rem; margin-bottom: 1.8rem; color: #f1f5f9;
  background: radial-gradient(ellipse at 95% 4%, #24594f 0%, #17283b 53%, #142031 100%);
}
.hero .tag {color: #91e9d5; font-size: .76rem; font-weight: 800; letter-spacing: .16em;}
.hero h1 {font-size: clamp(2.2rem, 6vw, 4.35rem); margin: .35rem 0; line-height: 1.1;}
.hero p {color: #c3d3de; margin: .8rem 0 0; max-width: 44rem;}
</style>
<div class="hero">
  <div class="tag">PDF STUDY WORKSPACE</div>
  <h1>Ask My Notes</h1>
  <p>Upload a PDF, ask a question, and open the pages that support the answer.</p>
</div>
""")


def setting(name, default=""):
    if name in os.environ:
        return os.environ[name].strip()
    try:
        return str(st.secrets.get(name, default)).strip()
    except StreamlitSecretNotFoundError:
        return default


def make_client():
    key = setting("GEMINI_API_KEY")
    if not key or key == "YOUR_GEMINI_API_KEY":
        raise InputError("The app owner needs to configure GEMINI_API_KEY.")
    return genai.Client(api_key=key, http_options=types.HttpOptions(timeout=30_000))


def display_error(error):
    if isinstance(error, InputError):
        st.warning(str(error))
    elif isinstance(error, errors.APIError):
        logger.warning("Gemini request failed with status %s", error.code)
        if error.code == 429:
            st.error("Gemini's usage limit was reached. Try again later.")
        elif error.code in (401, 403, 404):
            st.error("Gemini access failed. The app owner should check the key and model settings.")
        else:
            st.error("Gemini couldn't complete the request. Try again.")
    else:
        logger.warning("Request failed with %s", type(error).__name__)
        st.error("The request couldn't be completed. Try again or check the server logs.")


document_column, question_column = st.columns([2, 3], gap="large")

with document_column:
    with st.container(border=True):
        st.subheader("1. Add your PDF")
        upload = st.file_uploader(
            "Select a PDF", type=["pdf"], max_upload_size=MAX_MB,
            help=f"Up to {MAX_MB} MB and {MAX_PAGES} pages. Scanned pages need OCR first.",
        )
        st.caption("Indexing sends extracted text to Gemini for embeddings. Upload material you can share with Google.")

        pdf_bytes = upload.getvalue() if upload is not None else None
        fingerprint = hashlib.sha256(pdf_bytes).hexdigest() if pdf_bytes else None
        if fingerprint != st.session_state.get("active_pdf"):
            st.session_state.active_pdf = fingerprint
            st.session_state.pop("index", None)
            st.session_state.pop("result", None)

        if fingerprint and "index" not in st.session_state and st.button("Index document", type="primary"):
            progress = st.progress(0, text="Reading PDF…")

            def update_progress(done, total):
                progress.progress(done / total, text=f"Indexed {done} of {total} passages")

            try:
                with make_client() as client:
                    st.session_state.index = build_index(pdf_bytes, client, update_progress)
            except Exception as error:
                display_error(error)
            finally:
                progress.empty()

        index = st.session_state.get("index")
        if index is not None:
            st.success("Ready for questions")
            pages, passages = st.columns(2)
            pages.metric("PDF pages", index.page_count)
            passages.metric("Passages", len(index.passages))
            if index.blank_pages:
                st.caption(f"{index.blank_pages} page(s) had no selectable text and were skipped.")

with question_column:
    with st.container(border=True):
        st.subheader("2. Ask your document")
        if index is None:
            st.info("Index a PDF to unlock questions.")
        with st.form(f"question_{fingerprint or 'empty'}"):
            question = st.text_area(
                "Your question",
                placeholder="What are the main ideas in Chapter 2?",
                max_chars=MAX_QUESTION,
                disabled=index is None,
            )
            submitted = st.form_submit_button("Ask", type="primary", disabled=index is None)

        if submitted and index is not None:
            st.session_state.pop("result", None)
            try:
                question = validate_question(question)
                with st.spinner("Finding relevant passages and drafting an answer…"):
                    with make_client() as client:
                        result = answer_question(
                            question, client, index, setting("GEMINI_GENERATION_MODEL", DEFAULT_MODEL)
                        )
                st.session_state.result = (question, result)
            except Exception as error:
                display_error(error)

        saved_result = st.session_state.get("result")
        if saved_result:
            asked, result = saved_result
            st.subheader("Answer")
            st.text(asked)
            st.text(result["answer"])
            if result["sources"]:
                st.markdown("**Cited pages**")
                for passage in result["sources"]:
                    with st.expander(f"Page {passage.page} · {passage.id}"):
                        if passage.chapter:
                            st.text(passage.chapter)
                        st.text(passage.text)
            with st.expander("Which passages went to Gemini?"):
                for passage in result["retrieved"]:
                    st.text(f"Page {passage.page} · {passage.id}")
                    st.text(passage.text)
