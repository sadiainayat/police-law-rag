"""Offline tests. Bedrock is replaced by deterministic stand-ins: these prove the plumbing, NOT model quality."""
import hashlib
import io
import json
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
                    embedding_dim=64, chunk_tokens=120, chunk_overlap=20,
                    retriever="basic")  # the advanced retriever is tested in test_retrieval.py with stand-in models


class FakeBedrock:
    """Bag-of-words vectors, deliberately not unit length so normalisation is exercised."""

    def __init__(self):
        self.embedded = 0
        self.model_ids = []

    def invoke_model(self, modelId, body, contentType, accept):
        request = json.loads(body)
        self.embedded += 1
        self.model_ids.append(modelId)
        v = [0.01] * request["dimensions"]
        for word in request["inputText"].lower().split():
            v[int(hashlib.md5(word.encode()).hexdigest(), 16) % len(v)] += 3.0
        return {"body": io.BytesIO(json.dumps({"embedding": v}).encode())}


def fake_embedder(settings):
    bedrock = FakeBedrock()
    return EmbeddingGenerator(settings, client=bedrock), bedrock


def chat_client(create):
    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


def chat_reply(text):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))])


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


def test_embedding_cache_and_normalisation(settings):
    embedder, bedrock = fake_embedder(settings)
    first = embedder.embed_documents(["alpha beta", "gamma", "alpha beta"])
    assert bedrock.embedded == 2 and math.isclose(sum(x * x for x in first[0]), 1.0, rel_tol=1e-5)
    embedder.embed_documents(["alpha beta", "gamma"])
    assert bedrock.embedded == 2  # served from cache
    query = embedder.embed_query("alpha beta")
    assert len(query) == settings.embedding_dim and set(bedrock.model_ids) == {settings.embedding_model}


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
    sent = []
    client = chat_client(lambda **kw: sent.append(kw) or chat_reply("Up to three years [A]. See also [G]."))
    generator = AnswerGenerator(settings, client=client)
    result = generator.answer("q", [hit])
    assert result["sources"][0]["document"] == "PPC.pdf" and result["sources"][0]["label"] == "A"
    assert "G" in result["warning"]
    assert sent[0]["messages"][0]["role"] == "system" and "PPC.pdf" in sent[0]["messages"][1]["content"]
    assert 'id="A"' in sent[0]["messages"][1]["content"]  # sources are labelled with letters
    assert generator.answer("q", [])["answer"] == NOT_FOUND


def test_llm_falls_back_when_overloaded(settings):
    class Busy(Exception):
        status_code = 503

    def create(model, **kwargs):
        if model == settings.llm_model:
            raise Busy("high demand")
        return chat_reply("Yes [1].")

    client = chat_client(create)
    settings.max_retries = 0
    settings.llm_fallback_models = "backup-model"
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


# ---- Titan v2 embedding behaviour -------------------------------------------------------------------------------

def test_parallel_embedding_keeps_order_and_uses_threads(settings):
    import dataclasses
    import threading
    import time

    threads = set()

    class SlowBedrock(FakeBedrock):
        def invoke_model(self, modelId, body, contentType, accept):
            threads.add(threading.get_ident())
            time.sleep(0.02)  # lets the pool actually overlap requests
            return super().invoke_model(modelId, body, contentType, accept)

    s = dataclasses.replace(settings, embed_workers=4)
    parallel = EmbeddingGenerator(s, client=SlowBedrock())
    serial = EmbeddingGenerator(dataclasses.replace(s, embed_workers=1, db_dir=s.db_dir / "serial"), client=FakeBedrock())
    texts = [f"word{i} common" for i in range(12)]
    assert parallel.embed_documents(texts) == serial.embed_documents(texts)  # same vectors, same order
    assert len(threads) > 1


def test_titan_errors_from_botocore_are_classified():
    from botocore.exceptions import ClientError

    def error(code, status):
        return ClientError({"Error": {"Code": code, "Message": code}, "ResponseMetadata": {"HTTPStatusCode": status}},
                           "InvokeModel")

    calls, waits = [], []

    def throttled_twice():
        calls.append(1)
        if len(calls) < 3:
            raise error("ThrottlingException", 429)
        return "ok"

    assert call_with_retry(throttled_twice, 5, sleep=waits.append) == "ok" and len(waits) == 2

    def denied():
        raise error("AccessDeniedException", 403)

    with pytest.raises(ClientError):
        call_with_retry(denied, 5, sleep=waits.append)
    assert len(waits) == 2  # a permission error is not retried


def test_overlong_input_is_truncated_not_rejected(settings):
    from embeddings.embedding_generator import MAX_INPUT_CHARS

    sent = []

    class Recording(FakeBedrock):
        def invoke_model(self, modelId, body, contentType, accept):
            sent.append(len(json.loads(body)["inputText"]))
            return super().invoke_model(modelId, body, contentType, accept)

    embedder = EmbeddingGenerator(settings, client=Recording())
    assert len(embedder.embed_query("a " * 40_000)) == settings.embedding_dim
    assert sent == [MAX_INPUT_CHARS]


def test_documents_and_queries_share_cache_entries(settings):
    embedder, bedrock = fake_embedder(settings)
    embedder.embed_documents(["section 379 theft"])
    embedder.embed_query("section 379 theft")
    assert bedrock.embedded == 1


def test_rate_limiter_is_thread_safe():
    import threading

    limiter = RateLimiter(1000, 10**6)
    workers = [threading.Thread(target=lambda: [limiter.acquire(1, 5) for _ in range(50)]) for _ in range(8)]
    for w in workers:
        w.start()
    for w in workers:
        w.join()
    assert sum(e[1] for e in limiter.events) == 400  # no acquire was lost


def test_header_only_page_with_outlined_body_needs_ocr(tmp_path):
    """KP Police Act 2017: a running header is real text, the body is vector outlines (no text layer)."""
    doc = pymupdf.open()
    outlined = doc.new_page()
    outlined.insert_text((72, 40), "The Khyber Pakhtunkhwa Police Act, 2017   (Act No.II of 2017)   4")
    for i in range(300):  # glyph outlines are drawn as many separate small paths
        outlined.draw_rect(pymupdf.Rect(72 + (i % 40) * 10, 100 + (i // 40) * 12, 78 + (i % 40) * 10,
                                        108 + (i // 40) * 12), fill=(0, 0, 0))
    table = doc.new_page()  # a real text page with ruled lines must not be sent to OCR
    table.insert_textbox(pymupdf.Rect(72, 72, 540, 400), "Row of a table with plenty of genuine text in the cells. " * 12)
    for i in range(250):
        table.draw_line((72, 420 + i), (500, 420 + i))
    path = tmp_path / "outlined.pdf"
    doc.save(path)
    profiles = analyze_pages(path)
    assert profiles[0]["native_chars"] < 150 and profiles[1]["native_chars"] > 300  # the fixture is what it claims
    assert [p["needs_ocr"] for p in profiles] == [True, False]

def test_citation_styles_the_model_actually_uses(settings):
    hits = [{"text": f"t{i}", "score": 1.0, "metadata": {"doc_name": f"d{i}.pdf", "pages": str(i), "section": ""}}
            for i in (1, 2, 3)]
    reply = "Government supervises [B, Section 4]. The IGP administers [A, C] and [A][C]. Penalty in section [L]."
    client = chat_client(lambda **kw: chat_reply(reply))
    result = AnswerGenerator(settings, client=client).answer("q", hits)
    assert [s["label"] for s in result["sources"]] == ["A", "B", "C"]   # "Section 4" is not a source
    assert "L" in result["warning"] and "4" not in result["warning"]    # only the real mistake is reported


def test_the_documents_own_paragraph_numbers_are_not_citations(settings):
    """Seen live: a judgment's numbered paragraphs were cited as [10], [17] when sources were numbered 1 and 2."""
    hits = [{"text": f"t{i}", "score": 1.0, "metadata": {"doc_name": f"d{i}.pdf", "pages": str(i), "section": ""}}
            for i in (1, 2)]
    reply = "The revision was dismissed [10, 11]. It was incompetent [B]. See [Section 439] and para [17]."
    result = AnswerGenerator(settings, client=chat_client(lambda **kw: chat_reply(reply))).answer("q", hits)
    assert [s["label"] for s in result["sources"]] == ["B"]
    assert "warning" not in result                      # nothing here is a wrong citation, just paragraph numbers
    only_numbers = AnswerGenerator(settings, client=chat_client(lambda **kw: chat_reply("Dismissed [10, 11]."))).answer("q", hits)
    assert "no citations" in only_numbers["warning"]    # but an answer with no real citation is still flagged


def test_backup_key_is_used_only_when_the_main_key_fails(settings):
    class Rejected(Exception):
        status_code = 401

    class BadRequest(Exception):
        status_code = 400

    def failing(error):
        def create(**kwargs):
            raise error("no")
        return chat_client(create)

    backup = chat_client(lambda **kw: chat_reply("Yes [A]."))
    hit = {"text": "t", "score": 1, "metadata": {"doc_name": "a.pdf", "pages": "1", "section": ""}}
    settings.max_retries = 0

    result = AnswerGenerator(settings, client=failing(Rejected), backup_client=backup).answer("q", [hit])
    assert result["answer"] == "Yes [A]." and "backup key" in result["warning"]

    healthy = AnswerGenerator(settings, client=backup, backup_client=failing(Rejected)).answer("q", [hit])
    assert "backup key" not in healthy.get("warning", "")

    with pytest.raises(BadRequest):  # a faulty request would fail with any key
        AnswerGenerator(settings, client=failing(BadRequest), backup_client=backup).answer("q", [hit])
