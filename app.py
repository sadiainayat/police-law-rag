"""Streamlit UI: streamlit run app.py"""
import re

import streamlit as st

from config.settings import get_settings, setup_logging
from pipeline import RAGPipeline, discover

st.set_page_config(page_title="Police & Law RAG", layout="wide")


@st.cache_resource
def load_pipeline():
    setup_logging()
    return RAGPipeline(get_settings())


def safe_name(name):
    base = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name.replace("\\", "/").rsplit("/", 1)[-1]).strip(" .")
    return base or "upload.pdf"


def show_sources(sources, retrieved):
    if sources:
        st.markdown("**Sources**")
        for s in sources:
            st.text(f"[{s['n']}] {s['document']}  (page {s['pages']})")
    with st.expander("Retrieved passages"):
        for i, hit in enumerate(retrieved, 1):
            m = hit["metadata"]
            st.text(f"[{i}] {m['doc_name']} | page {m['pages']} | {m['content_type']} | score {hit['score']:.3f}")
            st.code(hit["text"], language=None, wrap_lines=True)


try:
    pipe = load_pipeline()
except Exception as exc:
    st.error(f"Could not start: {exc}")
    st.stop()

settings = pipe.s
if not settings.api_key:
    st.warning("GEMINI_API_KEY is not set. Add it to .env and restart: ingestion and chat need it.")

with st.sidebar:
    st.header("Documents")
    uploads = st.file_uploader("Upload PDFs", type="pdf", accept_multiple_files=True)
    if st.button("Ingest documents", type="primary", disabled=not settings.api_key):
        for upload in uploads or []:
            data = upload.getvalue()
            if not data.startswith(b"%PDF"):
                st.error(f"{upload.name} is not a PDF; skipped.")
                continue
            target = settings.input_dir / "uploads" / safe_name(upload.name)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        bar = st.progress(0.0, "Starting…")
        report = pipe.ingest(progress=lambda i, n, d: bar.progress(i / max(n, 1), f"{i}/{n} {d[-50:]}"))
        st.success(", ".join(f"{k}: {len(v)}" for k, v in report.items() if v) or "Nothing to ingest.")
        if report["pending"]:
            st.warning("Daily Gemini quota reached. Press the button again after it resets.")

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

st.title("Police & Law document assistant")
st.caption("Answers come only from the ingested documents. Check cited pages before relying on them.")
history = st.session_state.setdefault("history", [])
for turn in history:
    with st.chat_message("user"):
        st.text(turn["question"])
    with st.chat_message("assistant"):
        st.markdown(turn["answer"])
        show_sources(turn["sources"], turn["retrieved"])

question = st.chat_input("Ask a question about the documents", disabled=not settings.api_key)
if question:
    with st.chat_message("user"):
        st.text(question)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching and answering…"):
                result = pipe.ask(question, top_k, documents or None, types or None)
        except Exception as exc:
            st.error(f"Request failed: {exc}")
        else:
            st.markdown(result["answer"])
            st.caption(f"Model: {result.get('model', 'none')}")
            if result.get("warning"):
                st.warning(result["warning"])
            show_sources(result["sources"], result["retrieved"])
            history.append({"question": question, **result})
