"""Offline tests of the retrieval pipeline. The LLM and the reranker are stand-ins and Bedrock is faked, so these
prove the plumbing and the logic of each stage, NOT how good Ministral or BGE are. Chroma is real, on disk."""
import pytest
from test_pipeline import fake_embedder

from config.settings import Settings
from retrieval.hybrid_retriever import AdvancedRetriever, fuse
from retrieval.keyword_search import BM25Index, KeywordSearch, tokenize
from retrieval.parent_child import expand, join_overlap, split_header
from retrieval.query_analysis import QueryAnalyzer, clean_line, heuristic_kind, parse_kind, parse_list
from vector_db.chroma_store import ChromaStore


@pytest.fixture
def settings(tmp_path):
    return Settings(input_dir=tmp_path / "in", extracted_dir=tmp_path / "ex", db_dir=tmp_path / "db",
                    embedding_dim=64, top_k=3, candidate_k=10, parent_window=1, retriever="advanced")


class FakeLLM:
    """Answers by prompt type, like Ministral would. Records every call."""

    def __init__(self, kind="normal", down=False):
        self.kind, self.down, self.calls = kind, down, []

    def complete(self, system, user, max_tokens=300):
        self.calls.append(system.split()[0])
        if self.down:
            raise RuntimeError("model down")
        if system.startswith("You label"):
            return self.kind
        if system.startswith("Expand"):
            return 'Rewritten query: "powers of arrest of police officers"'
        return '```json\n["who administers the police in Balochistan", "who administers the police in Khyber Pakhtunkhwa"]\n```'


class WordOverlapReranker:
    """Scores a chunk by the share of query words it contains."""

    def score(self, query, texts):
        words = set(tokenize(query))
        return [len(words & set(tokenize(t))) / max(1, len(words)) for t in texts]


class BrokenReranker:
    def score(self, query, texts):
        raise OSError("model files not found")


def chunk(doc, index, text, section="", page=None, kind="paragraph"):
    page = page or index + 1
    return {"id": f"{doc}-{index}", "text": f"Document: {doc}\n" + (f"Section: {section}\n" if section else "") + text,
            "metadata": {"doc_id": doc, "doc_name": doc, "chunk_index": index, "page_start": page, "page_end": page,
                         "pages": str(page), "section": section, "content_type": kind, "strategy": "recursive",
                         "ocr": False, "doc_labels": "paragraph"}}


def load(store, embedder, doc, chunks):
    store.replace_document(doc, chunks, embedder.embed_documents([c["text"] for c in chunks]))


@pytest.fixture
def library(settings):
    embedder, _ = fake_embedder(settings)
    store = ChromaStore(settings)
    load(store, embedder, "Police Order.pdf", [
        chunk("Police Order.pdf", 0, "Article 4 duties of police protect life property and liberty", "Chapter II"),
        chunk("Police Order.pdf", 1, "Article 5 the police shall not be used for private purposes", "Chapter II"),
        chunk("Police Order.pdf", 2, "Contents of the Police Order chapter list", "", kind="toc"),
    ])
    load(store, embedder, "Penal Code.pdf", [
        chunk("Penal Code.pdf", 0, "379. Punishment for theft imprisonment up to three years or fine", "Of Theft"),
        chunk("Penal Code.pdf", 1, "489-F dishonestly issuing a cheque punishment three years", "Of Cheques"),
    ])
    load(store, embedder, "Traffic Rules.pdf", [chunk("Traffic Rules.pdf", 0, "wardens regulate vehicles at junctions")])
    return store, embedder


# ---- keyword search --------------------------------------------------------------------------------------------

def test_tokenizer_keeps_section_numbers_and_legal_words():
    assert "489-f" in tokenize("Section 489-F of the Code") and "489" in tokenize("Section 489-F of the Code")
    assert "shall" in tokenize("He shall not") and "the" not in tokenize("the court")


def test_bm25_ranks_exact_token_and_honours_filters(library):
    store, _ = library
    keyword = KeywordSearch(store)
    top = keyword.search("section 489-F", 3)
    assert top[0]["metadata"]["doc_name"] == "Penal Code.pdf" and "489-F" in top[0]["text"]
    assert {h["metadata"]["doc_name"] for h in keyword.search("police", 5, documents=["Traffic Rules.pdf"])} <= {"Traffic Rules.pdf"}
    assert all(h["metadata"]["content_type"] != "toc" for h in keyword.search("contents chapter list", 10))
    assert keyword.search("contents chapter list", 10, content_types=["toc"])  # allowed when asked for explicitly
    assert keyword.search("zzzunknownzzz", 5) == []


def test_keyword_index_rebuilds_after_ingestion_changes(library):
    store, embedder = library
    keyword = KeywordSearch(store)
    assert keyword.search("extradition", 3) == []
    load(store, embedder, "Treaty.pdf", [chunk("Treaty.pdf", 0, "extradition of fugitives between states")])
    store.record("Treaty.pdf", doc_name="Treaty.pdf", status="ingested")  # what ingestion does after storing
    assert keyword.search("extradition", 3)[0]["metadata"]["doc_name"] == "Treaty.pdf"


def test_bm25_prefers_rarer_terms():
    index = BM25Index([{"id": "a", "text": "police police police common"}, {"id": "b", "text": "police cheque"}])
    assert index.search("cheque police", 2)[0]["id"] == "b"


# ---- merge -----------------------------------------------------------------------------------------------------

def test_fusion_rewards_chunks_found_by_both_searches_and_caps_the_pool():
    vector = [{"id": "a", "text": "a"}, {"id": "b", "text": "b"}, {"id": "c", "text": "c"}]
    keyword = [{"id": "c", "text": "c"}, {"id": "d", "text": "d"}]
    merged = fuse([("vector", vector), ("keyword", keyword)], limit=3)
    assert [h["id"] for h in merged][0] in ("a", "c") and len(merged) == 3
    both = next(h for h in fuse([("vector", vector), ("keyword", keyword)], 10) if h["id"] == "c")
    assert set(both["found_by"]) == {"vector", "keyword"} and both["found_by"]["vector"] == 3


# ---- query classification / rewriting / multi-query ------------------------------------------------------------

def test_parsers_tolerate_messy_model_output():
    assert parse_kind("Complex.") == "complex" and parse_kind("I think it is VAGUE") == "vague" and parse_kind("??") is None
    assert parse_list('Here you go:\n```json\n["a", " b ", 3, ""]\n```') == ["a", "b"] and parse_list("not json") == []
    assert clean_line('Rewritten query: "arrest powers"\nextra') == "arrest powers"


def test_heuristics_used_when_model_is_down():
    assert heuristic_kind("police powers?") == "vague"
    assert heuristic_kind("Compare the Balochistan and KP Police Acts") == "complex"
    assert heuristic_kind("What is the punishment for theft under section 379?") == "normal"


def test_normal_query_costs_one_model_call_and_is_not_changed(settings):
    llm = FakeLLM("normal")
    plan = QueryAnalyzer(llm, settings).analyze("What is the punishment for theft under section 379?")
    assert plan.kind == "normal" and plan.queries == [plan.search_query] and llm.calls == ["You"]


def test_vague_query_is_rewritten_and_keeps_its_numbers(settings):
    plan = QueryAnalyzer(FakeLLM("vague"), settings).analyze("powers under 54?")
    assert plan.kind == "vague" and plan.rewritten == "powers of arrest of police officers 54"
    assert plan.queries == [plan.rewritten, "powers under 54?"] and plan.search_query == plan.rewritten


def test_complex_query_is_split_and_original_is_reranked_against(settings):
    question = "Compare who administers the police in Balochistan and Khyber Pakhtunkhwa"
    plan = QueryAnalyzer(FakeLLM("complex"), settings).analyze(question)
    assert plan.kind == "complex" and plan.queries[0] == question and len(plan.queries) == 3
    assert plan.search_query == question


def test_model_failure_degrades_to_rules_with_a_warning(settings):
    plan = QueryAnalyzer(FakeLLM(down=True), settings).analyze("police powers?")
    assert plan.kind == "vague" and plan.queries == ["police powers?"] and plan.warnings
    plan = QueryAnalyzer(FakeLLM("complex", down=False), settings).analyze("x")  # classifier ok
    broken = FakeLLM("complex")
    broken.complete = lambda system, user, max_tokens=300: ("complex" if system.startswith("You label") else "oops")
    plan = QueryAnalyzer(broken, settings).analyze("compare A and B")
    assert plan.kind == "complex" and plan.queries == ["compare A and B"] and "Multi-query" in plan.warnings[0]


def test_query_analysis_can_be_switched_off(settings):
    llm = FakeLLM("complex")
    settings.query_analysis = False
    assert QueryAnalyzer(llm, settings).analyze("anything at all").kind == "normal" and llm.calls == []


# ---- parent-child ----------------------------------------------------------------------------------------------

def test_join_overlap_removes_the_repeated_text():
    shared = "the quick brown fox jumps over the lazy dog again and again"
    assert join_overlap("start " + shared, shared + " end") == "start " + shared + " end"
    assert join_overlap("one", "two") == "one\ntwo"
    assert split_header("Document: a.pdf\nSection: S\nbody") == ("Document: a.pdf\nSection: S\n", "body")


def test_parent_merges_touching_hits_and_stops_at_other_material(settings):
    store, embedder = ChromaStore(settings), fake_embedder(settings)[0]
    overlaps = [f"OVERLAP{i} " + "x" * 50 for i in range(6)]
    # As the real chunker does it: each chunk STARTS with the end of the previous one.
    pieces = [(overlaps[i - 1] + " " if i else "") + f"unique{i} body{i} " + overlaps[i] for i in range(5)]
    docs = [chunk("Act.pdf", i, pieces[i], "S1" if i < 4 else "S2", page=i + 1 if i < 4 else 20) for i in range(5)]
    load(store, embedder, "Act.pdf", docs)
    hits = [{**docs[2], "score": 0.9}, {**docs[3], "score": 0.7}]
    (parent,) = expand(hits, store, window=1)
    assert parent["parent_chunks"] == 3 and parent["children"] == ["Act.pdf-2", "Act.pdf-3"]  # chunks 1, 2, 3
    assert parent["metadata"]["pages"] == "2-4" and parent["score"] == 0.9
    assert "body1" in parent["text"] and "body3" in parent["text"] and "body0" not in parent["text"]
    assert "body4" not in parent["text"]  # different section, far-away page: not a continuation
    assert parent["text"].count(overlaps[1]) == 1 and parent["text"].count("Document: Act.pdf") == 1


def test_parent_window_zero_returns_the_matched_chunks_only(settings):
    store, embedder = ChromaStore(settings), fake_embedder(settings)[0]
    docs = [chunk("Act.pdf", i, f"text {i}") for i in range(3)]
    load(store, embedder, "Act.pdf", docs)
    out = expand([{**docs[1], "score": 1.0}], store, window=0)
    assert out[0]["text"] == docs[1]["text"] and out[0]["parent_chunks"] == 1


def test_contents_pages_never_join_a_parent(settings):
    store, embedder = ChromaStore(settings), fake_embedder(settings)[0]
    docs = [chunk("Act.pdf", 0, "contents list", kind="toc"), chunk("Act.pdf", 1, "real text"),
            chunk("Act.pdf", 2, "more real text")]
    load(store, embedder, "Act.pdf", docs)
    (parent,) = expand([{**docs[1], "score": 1.0}], store, window=1)
    assert "contents list" not in parent["text"] and "more real text" in parent["text"]


# ---- the whole pipeline ----------------------------------------------------------------------------------------

def make_retriever(settings, library, llm=None, reranker=None):
    store, embedder = library
    return AdvancedRetriever(store, embedder, settings, llm=llm or FakeLLM("normal"),
                             reranker=reranker or WordOverlapReranker())


def test_pipeline_finds_the_exact_section_and_reports_every_stage(settings, library):
    hits, trace = make_retriever(settings, library).retrieve_with_trace("punishment for theft 379")
    assert hits[0]["metadata"]["doc_name"] == "Penal Code.pdf" and "379." in hits[0]["text"]
    assert trace["query_type"] == "normal" and trace["merged"] <= settings.candidate_k
    assert trace["reranker"] == settings.reranker_model and set(trace["timings"]) >= {"search", "rerank"}
    assert not trace["warnings"] and len(hits) <= settings.top_k
    assert hits[0]["parent_chunks"] == 2  # the neighbouring Penal Code chunk joined as context


def test_metadata_filters_apply_to_both_searches(settings, library):
    retriever = make_retriever(settings, library)
    hits = retriever.retrieve("theft punishment police", documents=["Traffic Rules.pdf"])
    assert {h["metadata"]["doc_name"] for h in hits} == {"Traffic Rules.pdf"}
    assert all(h["metadata"]["content_type"] != "toc" for h in retriever.retrieve("contents chapter list"))
    assert retriever.retrieve("contents chapter list", content_types=["toc"])[0]["metadata"]["content_type"] == "toc"


def test_complex_query_searches_each_sub_query(settings, library):
    _, trace = make_retriever(settings, library, llm=FakeLLM("complex")).retrieve_with_trace(
        "Compare who administers the police in Balochistan and Khyber Pakhtunkhwa")
    assert trace["query_type"] == "complex" and len(trace["queries"]) == 3


def test_reranker_failure_is_reported_not_hidden(settings, library):
    hits, trace = make_retriever(settings, library, reranker=BrokenReranker()).retrieve_with_trace("theft 379")
    assert hits and trace["reranker"] is None and "Reranker unavailable" in trace["warnings"][0]
    assert hits[0]["metadata"]["doc_name"] == "Penal Code.pdf"  # merged vector + keyword order is still sensible


def test_llm_down_still_retrieves(settings, library):
    hits, trace = make_retriever(settings, library, llm=FakeLLM(down=True)).retrieve_with_trace("theft 379")
    assert hits and any("classifier unavailable" in w for w in trace["warnings"])


def test_empty_query_and_empty_collection(settings, tmp_path):
    embedder, _ = fake_embedder(settings)
    retriever = AdvancedRetriever(ChromaStore(settings), embedder, settings, llm=FakeLLM(), reranker=WordOverlapReranker())
    with pytest.raises(ValueError):
        retriever.retrieve("   ")
    hits, trace = retriever.retrieve_with_trace("anything")
    assert hits == [] and trace["final"] == []


def test_pipeline_ask_passes_warnings_to_the_user(settings, library):
    from pipeline import RAGPipeline

    class Generator(FakeLLM):
        def answer(self, question, hits):
            return {"answer": "Up to three years [1].", "sources": [], "found": True, "model": "fake"}

    pipe = RAGPipeline(settings, embedder=library[1], generator=Generator("normal"))
    pipe.retriever.reranker = BrokenReranker()
    result = pipe.ask("theft 379")
    assert "Reranker unavailable" in result["warning"] and result["trace"]["retriever"] == "advanced"
