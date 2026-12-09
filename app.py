"""Streamlit UI: streamlit run app.py"""
import logging
import re
import time
from datetime import datetime

import streamlit as st

from config.settings import get_settings, setup_logging
from export.branding import POLICE_NAME, header_html, logo_path
from export.exporters import FORMATS, file_name
from generation.answer_generator import label
from guardrails.rules import allow_request, check_upload
from pipeline import RAGPipeline, discover

CREST = str(logo_path("police")) if logo_path("police") else None
st.set_page_config(page_title=f"Police & Law RAG | {POLICE_NAME}", page_icon=CREST, layout="wide")


@st.cache_resource(show_spinner="Loading the search models (about a minute the first time)...")
def load_pipeline():
    setup_logging()
    pipe = RAGPipeline(get_settings())
    reranker = getattr(pipe.retriever, "reranker", None)
    if reranker is not None:
        try:
            reranker.score("warm up", ["warm up"])  # load now, so the first question is not the slow one
        except Exception as exc:  # reported again, with the reason, on the first question
            logging.getLogger(__name__).warning("Reranker did not load at start-up: %s", exc)
    return pipe


def safe_name(name):
    base = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name.replace("\\", "/").rsplit("/", 1)[-1]).strip(" .")
    return base or "upload.pdf"


def show_trace(trace):
    """What each retrieval stage did, so an unexpected answer can be explained."""
    if not trace or trace.get("retriever") != "advanced":
        return
    with st.expander("How the passages were found"):
        st.text(f"Question type: {trace['query_type']}")
        for q in trace["queries"]:
            st.text(f"Searched: {q}")
        st.text(f"Candidates: vector {trace['vector_candidates']}, keyword {trace['keyword_candidates']}, "
                f"merged {trace['merged']}, reranked by {trace.get('reranker') or 'NOT USED'}")
        st.text("Seconds: " + ", ".join(f"{k} {v}" for k, v in trace["timings"].items()))


def show_export(turn, index):
    """Download buttons for one answer. Files are built only when a button is pressed."""
    st.caption("Export this answer")
    for column, (name, (extension, mime, build)) in zip(st.columns([1, 1, 1, 1, 4]), FORMATS.items()):
        column.download_button(name, data=lambda build=build: build(turn), file_name=file_name(turn, extension),
                               mime=mime, key=f"export-{index}-{extension}", on_click="ignore")


def show_sources(sources, retrieved, trace=None):
    if sources:
        st.markdown("**Sources**")
        for s in sources:
            st.text(f"[{s['label']}] {s['document']}  (page {s['pages']})")
    show_trace(trace)
    with st.expander("Retrieved passages"):
        for i, hit in enumerate(retrieved, 1):
            m = hit["metadata"]
            st.text(f"[{label(i)}] {m['doc_name']} | page {m['pages']} | {m['content_type']} | score {hit['score']:.3f}")
            st.code(hit["text"], language=None, wrap_lines=True)


try:
    pipe = load_pipeline()
except Exception as exc:
    st.error(f"Could not start: {exc}")
    st.stop()

settings = pipe.s
if not settings.api_key:
    st.warning("AWS_BEARER_TOKEN_BEDROCK is not set. Add it to .env and restart: ingestion and chat need it.")

with st.sidebar:
    st.header("Documents")
    uploads = st.file_uploader("Upload PDFs", type="pdf", accept_multiple_files=True)
    if st.button("Ingest documents", type="primary", disabled=not settings.api_key):
        if len(uploads or []) > settings.max_upload_files:
            st.error(f"Only the first {settings.max_upload_files} files are accepted at a time.")
        for upload in (uploads or [])[:settings.max_upload_files]:
            data = upload.getvalue()
            problem = check_upload(data, settings.max_upload_mb)
            if problem:
                st.error(f"{safe_name(upload.name)} skipped: {problem}.")
                continue
            target = settings.input_dir / "uploads" / safe_name(upload.name)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        bar = st.progress(0.0, "Starting…")
        report = pipe.ingest(progress=lambda i, n, d: bar.progress(i / max(n, 1), f"{i}/{n} {d[-50:]}"))
        st.success(", ".join(f"{k}: {len(v)}" for k, v in report.items() if v) or "Nothing to ingest.")
        if report["pending"]:
            st.warning("Bedrock quota reached. Press the button again later; finished work is kept.")

    records = pipe.store.records()
    done = [r for r in records.values() if r["status"] == "ingested"]
    a, b = st.columns(2)
    a.metric("PDFs in folder", len(discover(settings.input_dir)) if settings.input_dir.exists() else 0)
    b.metric("Processed", len(done))
    a.metric("Elements", sum(r["elements"] for r in done))
    b.metric("Chunks", pipe.store.count())
    if records:
        with st.expander("Ingestion status"):
            st.dataframe([{"document": r["doc_name"], "status": r["status"], "pages": r["pages"],
                           "chunks": r["chunks"], "types": r["labels"], "notes": r["detail"]}
                          for r in records.values()], hide_index=True)

    st.header("Search filters")
    documents = st.multiselect("Documents", sorted(r["doc_name"] for r in done))
    types = st.multiselect("Content types", ["section", "paragraph", "table", "key_value", "toc"])
    top_k = st.slider("Passages to retrieve", 1, 15, settings.top_k)

st.html(header_html())
st.caption("Answers come only from the ingested documents. Check cited pages before relying on them.")
history = st.session_state.setdefault("history", [])
for index, turn in enumerate(history):
    with st.chat_message("user"):
        st.text(turn["question"])
    with st.chat_message("assistant", avatar=CREST):
        st.markdown(turn["answer"])
        show_sources(turn["sources"], turn["retrieved"], turn.get("trace"))
        show_export(turn, index)

question = st.chat_input("Ask a question about the documents", disabled=not settings.api_key,
                         max_chars=settings.max_question_chars if settings.guardrails else None)
if question and settings.guardrails and not allow_request(st.session_state.setdefault("asked", []),
                                                           settings.questions_per_minute, time.monotonic()):
    st.warning(f"Too many questions: the limit is {settings.questions_per_minute} per minute. Please wait a moment.")
elif question:
    with st.chat_message("user"):
        st.text(question)
    with st.chat_message("assistant", avatar=CREST):
        try:
            with st.spinner("Searching and answering…"):
                result = pipe.ask(question, top_k, documents or None, types or None)
        except Exception as exc:
            # Details (paths, service messages) go to the log, not to the screen.
            logging.getLogger(__name__).error("Request failed", exc_info=True)
            st.error(f"Request failed ({type(exc).__name__}). Details are in the terminal log.")
        else:
            st.markdown(result["answer"])
            st.caption(f"Model: {result.get('model', 'none')}")
            if result.get("warning"):
                st.warning(result["warning"])
            show_sources(result["sources"], result["retrieved"], result.get("trace"))
            history.append({"question": question, "asked_at": datetime.now().strftime("%Y-%m-%d %H:%M"), **result})
            show_export(history[-1], len(history) - 1)
