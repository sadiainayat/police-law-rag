"""Offline tests. Gemini is replaced by deterministic stand-ins: these prove the plumbing, NOT model quality."""
import hashlib
import math
from types import SimpleNamespace

import pymupdf
import pytest

from chunking.chunking_router import route_and_chunk
from chunking.recursive_chunker import chunk_segments, estimate_tokens
from chunking.table_chunker import chunk_table, merge_continuations
from config.settings import Settings
from embeddings.embedding_generator import (EmbeddingGenerator, QuotaExhausted, RateLimiter, call_with_retry)
from gateway.document_classifier import classify_element
from gateway.layout_analyzer import analyze_pages, assign_sections
from generation.answer_generator import NOT_FOUND, AnswerGenerator


@pytest.fixture
def settings(tmp_path):
    return Settings(input_dir=tmp_path / "in", extracted_dir=tmp_path / "ex", db_dir=tmp_path / "db",
                    embedding_dim=64, chunk_tokens=120, chunk_overlap=20)


class FakeModels:
    """Bag-of-words vectors, deliberately not unit length so normalisation is exercised."""

    def __init__(self):
        self.embedded = 0
        self.tasks = []

    def embed_content(self, model, contents, config):
        self.embedded += len(contents)
        self.tasks.append(config.task_type)
        out = []
        for text in contents:
            v = [0.01] * config.output_dimensionality
            for word in text.lower().split():
                v[int(hashlib.md5(word.encode()).hexdigest(), 16) % len(v)] += 3.0
            out.append(SimpleNamespace(values=v))
        return SimpleNamespace(embeddings=out)


def fake_embedder(settings):
    models = FakeModels()
    return EmbeddingGenerator(settings, client=SimpleNamespace(models=models)), models


def test_recursive_chunks_respect_size_overlap_and_pages():
    segments = [(" ".join(f"Sentence {p}-{i} has some words." for i in range(30)), p) for p in (1, 2)]
    chunks = chunk_segments(segments, 100, 25)
    assert len(chunks) > 3
    assert all(estimate_tokens(c["text"]) <= 110 for c in chunks)
    assert chunks[0]["page_start"] == 1 and chunks[-1]["page_end"] == 2
    assert chunks[0]["text"].split("\n")[-1] in chunks[1]["text"]  # overlap
    joined = " ".join(c["text"] for c in chunks)
    assert all(f"Sentence 2-{i} " in joined for i in range(30))  # nothing lost


def test_table_header_repeats_and_rows_survive():
    table = {"page": 3, "header": ["Year", "Male", "Female"], "caption": "Teachers",
             "rows": [[str(1990 + i), str(1000 + i), str(900 + i)] for i in range(60)]}
    chunks = chunk_table(table, 100)
    assert len(chunks) > 1
    assert all("| Year | Male | Female |" in c["text"] and "Teachers" in c["text"] for c in chunks)
    assert all(any(f"| {1990 + i} |" in c["text"] for c in chunks) for i in range(60))


def test_table_continuation_is_merged_with_page_range():
    a = {"page": 4, "header": ["A", "B"], "rows": [["1", "2"]], "caption": ""}
    b = {"page": 5, "header": ["A", "B"], "rows": [["3", "4"]], "caption": "", "adjacent": True}
    merged = merge_continuations([a, b])
    assert len(merged) == 1 and merged[0]["row_pages"] == [4, 5]
    assert chunk_table(merged[0], 200)[0]["page_end"] == 5


def test_statute_sections_and_key_value_detection():
    els = [{"type": "heading", "page": 1, "text": "CHAPTER XVII"},
           {"type": "paragraph", "page": 1, "text": "379. Punishment for theft.—Whoever commits theft shall be."},
           {"type": "list_item", "page": 2, "text": "2. The appellant was convicted by the trial court."}]
    assign_sections(els)
    assert els[1]["section_number"] == "379"
    assert els[1]["section_path"] == "CHAPTER XVII > 379. Punishment for theft"
    assert "section_number" not in els[2]  # ordinary numbered paragraph
    form = classify_element({"type": "paragraph", "text": "Name of Owner ________\nDistrict ________"})
    assert form["type"] == "key_value"


def test_plain_style_sections_only_in_documents_with_contents():
    line = "379. Punishment for theft. Whoever commits theft shall be punished."
    statute = [{"type": "toc", "page": 1, "text": "379. Punishment for theft"},
               {"type": "paragraph", "page": 2, "text": line},
               {"type": "heading", "page": 2, "text": "Illustrations"}]
    assign_sections(statute)
    assert statute[1]["section_number"] == "379" and "379" in statute[2]["section_path"]
    judgment = [{"type": "paragraph", "page": 1, "text": "2. Appellant filed this appeal. The trial court erred."}]
    assert "section_number" not in assign_sections(judgment)[0]


def test_garbled_text_is_rejected():
    from gateway.layout_analyzer import is_garbled

    assert is_garbled(",g)tttr;;tf t,I(rrxo) Q{ ttrtzt LOno) sv$ JP'r Jt* rti L :t Jcp,r $v, " * 6)
    assert not is_garbled("The police officer shall record every visit in the station diary without delay. " * 5)
    assert not is_garbled("1996-97 78423 42161 36262 " * 10)


def test_scanned_page_detection(tmp_path):
    doc = pymupdf.open()
    doc.new_page().insert_text((72, 72), "A born digital page with a reasonably long line of text. " * 2)
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 200, 280), False)
    pix.clear_with(180)
    page = doc.new_page()
    page.insert_image(page.rect, pixmap=pix)
    path = tmp_path / "mixed.pdf"
    doc.save(path)
    assert [p["needs_ocr"] for p in analyze_pages(path)] == [False, True]


def test_router_metadata(settings):
    extraction = {"doc_name": "Act.pdf", "classification": {"labels": ["sectioned", "table"]}, "elements": [
        {"type": "paragraph", "page": 1, "text": "379. Punishment for theft.— imprisonment.", "section_path": "379"},
        {"type": "table", "page": 2, "header": ["A"], "rows": [["x"]], "caption": "", "markdown": "A\nx",
         "text": "", "section_path": "379"}]}
    chunks = route_and_chunk(extraction, "d/Act.pdf", settings)
    assert [c["metadata"]["strategy"] for c in chunks] == ["structural", "table"]
    assert chunks[1]["metadata"]["pages"] == "2" and "Section: 379" in chunks[1]["text"]


def test_embedding_cache_normalisation_and_task_types(settings):
    embedder, models = fake_embedder(settings)
    first = embedder.embed_documents(["alpha beta", "gamma", "alpha beta"])
    assert models.embedded == 2 and math.isclose(sum(x * x for x in first[0]), 1.0, rel_tol=1e-5)
    embedder.embed_documents(["alpha beta", "gamma"])
    assert models.embedded == 2  # served from cache
    embedder.embed_query("alpha beta")
    assert models.tasks[-1] == "RETRIEVAL_QUERY" and models.tasks[0] == "RETRIEVAL_DOCUMENT"


def test_retry_and_daily_quota():
    class Err(Exception):
        def __init__(self, code, msg):
            super().__init__(msg)
            self.code = code

    calls, waits = [], []

    def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise Err(503, "unavailable")
        return "ok"

    assert call_with_retry(flaky, 5, sleep=waits.append) == "ok" and len(waits) == 2

    def daily():
        raise Err(429, "Quota exceeded: GenerateRequestsPerDayPerProject")

    with pytest.raises(QuotaExhausted):
        call_with_retry(daily, 5, sleep=waits.append)

    def bad():
        raise Err(400, "bad request")

    with pytest.raises(Err):
        call_with_retry(bad, 5, sleep=waits.append)
    assert len(waits) == 2  # no retry on a client error


def test_rate_limiter_waits():
    now = [0.0]
    limiter = RateLimiter(10, 1000, clock=lambda: now[0], sleep=lambda s: now.__setitem__(0, now[0] + s))
    limiter.acquire(10, 10)
    limiter.acquire(1, 10)
    assert now[0] >= 60


def test_answer_citations_and_empty_retrieval(settings):
    hit = {"text": "Theft is punished with three years.", "score": 0.9,
           "metadata": {"doc_name": "PPC.pdf", "pages": "5", "section": "379", "ocr": False}}
    reply = SimpleNamespace(text="Up to three years [1]. See also [7].")
    client = SimpleNamespace(models=SimpleNamespace(generate_content=lambda **kw: reply))
    generator = AnswerGenerator(settings, client=client)
    result = generator.answer("q", [hit])
    assert result["sources"][0]["document"] == "PPC.pdf" and "7" in result["warning"]
    assert generator.answer("q", [])["answer"] == NOT_FOUND


def test_llm_falls_back_when_overloaded(settings):
    class Busy(Exception):
        code = 503

    def generate_content(model, **kwargs):
        if model == settings.llm_model:
            raise Busy("high demand")
        return SimpleNamespace(text="Yes [1].")

    client = SimpleNamespace(models=SimpleNamespace(generate_content=generate_content))
    settings.max_retries = 0
    hit = {"text": "t", "score": 1, "metadata": {"doc_name": "a.pdf", "pages": "1", "section": ""}}
    assert AnswerGenerator(settings, client=client).answer("q", [hit])["model"] != settings.llm_model


def _write_pdf(path, lines):
    doc = pymupdf.open()
    page = doc.new_page()
    for i, line in enumerate(lines):
        page.insert_text((72, 72 + 24 * i), line)
    path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(path)
    doc.close()


def test_incremental_ingestion_persistence_and_retrieval(settings, monkeypatch):
    """Real Chroma on disk; extraction uses the PyMuPDF path so the test does not load Docling models."""
    import gateway.pdf_extractor as extractor
    from pipeline import RAGPipeline

    monkeypatch.setattr(extractor, "_docling_elements",
                        lambda path, first, last, ocr, scale: extractor._pymupdf_elements(path, range(first, last + 1)))
    one, two = settings.input_dir / "theft.pdf", settings.input_dir / "traffic.pdf"
    _write_pdf(one, ["379. Punishment for theft.- Whoever commits theft shall be punished."])
    _write_pdf(two, ["Traffic wardens shall regulate vehicles at busy road junctions."])
    embedder, models = fake_embedder(settings)
    pipe = RAGPipeline(settings, embedder=embedder)

    assert len(pipe.ingest()["ingested"]) == 2
    count, used = pipe.store.count(), models.embedded
    assert len(pipe.ingest()["unchanged"]) == 2 and models.embedded == used

    reopened = RAGPipeline(settings, embedder=embedder)
    assert reopened.store.count() == count
    top = reopened.retriever.retrieve("punishment for theft under section 379", top_k=1)[0]
    assert top["metadata"]["doc_name"] == "theft.pdf" and top["metadata"]["pages"] == "1"
    only = reopened.retriever.retrieve("theft", documents=["traffic.pdf"])
    assert {h["metadata"]["doc_name"] for h in only} == {"traffic.pdf"}

    (settings.input_dir / "copy.pdf").write_bytes(one.read_bytes())
    assert reopened.ingest()["duplicate"] == ["copy.pdf"] and reopened.store.count() == count

    _write_pdf(two, ["Night patrol officers must record every visit in the station diary."])
    assert reopened.ingest()["ingested"] == ["traffic.pdf"]
    texts = " ".join(reopened.store.collection.get()["documents"])
    assert "Night patrol" in texts and "Traffic wardens" not in texts

    (settings.input_dir / "broken.pdf").write_bytes(b"%PDF-1.4 garbage")
    assert reopened.ingest()["failed"] == ["broken.pdf"]
    two.unlink()
    assert "traffic.pdf" in reopened.prune()


def test_collection_refuses_mixed_embedding_sizes(settings):
    from dataclasses import replace

    from vector_db.chroma_store import ChromaStore

    ChromaStore(settings)
    with pytest.raises(RuntimeError, match="cannot be mixed"):
        ChromaStore(replace(settings, embedding_dim=128))
