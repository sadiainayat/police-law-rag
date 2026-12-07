"""The retrieval pipeline:

query -> classifier -> (rewrite | multi-query | pass) -> metadata filter -> vector search + keyword search
      -> merge (top 50) -> BGE cross-encoder reranker -> top 5 chunks -> parent-child expansion -> LLM

Every stage records what it did in a trace, so a surprising answer can be explained.
"""
import logging
import time

from retrieval.keyword_search import KeywordSearch
from retrieval.parent_child import expand
from retrieval.query_analysis import QueryAnalyzer
from retrieval.reranker import BGEReranker
from retrieval.retriever import Retriever

log = logging.getLogger(__name__)
RRF_K = 60  # standard damping constant for reciprocal rank fusion


def fuse(ranked_lists, limit):
    """Reciprocal rank fusion. Each list is best-first; a chunk found by several searches rises to the top.
    Needs no score scaling, which matters because cosine similarity and BM25 are not comparable."""
    pool = {}
    for source, hits in ranked_lists:
        for rank, hit in enumerate(hits, 1):
            entry = pool.setdefault(hit["id"], {**hit, "fused": 0.0, "found_by": {}})
            entry["fused"] += 1.0 / (RRF_K + rank)
            entry["found_by"].setdefault(source, rank)  # best rank per search type
    return sorted(pool.values(), key=lambda h: -h["fused"])[:limit]


class AdvancedRetriever:
    def __init__(self, store, embedder, settings, llm, keyword=None, reranker=None, analyzer=None):
        self.store, self.embedder, self.s = store, embedder, settings
        self.analyzer = analyzer or QueryAnalyzer(llm, settings)
        self.keyword = keyword or KeywordSearch(store)
        self.reranker = reranker or BGEReranker(settings.reranker_model, settings.rerank_max_length)

    def retrieve(self, query, top_k=None, documents=None, content_types=None):
        return self.retrieve_with_trace(query, top_k, documents, content_types)[0]

    def retrieve_with_trace(self, query, top_k=None, documents=None, content_types=None):
        if not query or not query.strip():
            raise ValueError("Query is empty")
        k, pool = top_k or self.s.top_k, self.s.candidate_k
        warnings, timings = [], {}
        trace = {"retriever": "advanced", "filters": {"documents": list(documents or []),
                                                      "content_types": list(content_types or [])},
                 "warnings": warnings, "timings": timings}

        def stage(name, started):
            timings[name] = round(time.perf_counter() - started, 2)

        # 1-2. Classify, then rewrite / split / pass through.
        t = time.perf_counter()
        plan = self.analyzer.analyze(query)
        stage("query_analysis", t)
        warnings += plan.warnings
        trace.update(query_type=plan.kind, queries=plan.queries, rewritten=plan.rewritten)

        # 3-4. Metadata filter applied to both searches, then the two searches for every query.
        where = Retriever._where(documents, content_types)
        t = time.perf_counter()
        ranked, vector_total, keyword_total = [], 0, 0
        for q in plan.queries:
            vector_hits = self.store.query(self.embedder.embed_query(q), pool, where=where)
            ranked.append(("vector", vector_hits))
            vector_total += len(vector_hits)
            try:
                keyword_hits = self.keyword.search(q, pool, documents, content_types)
                ranked.append(("keyword", keyword_hits))
                keyword_total += len(keyword_hits)
            except Exception as exc:  # the vector results are still good; say so rather than fail
                warnings.append(f"Keyword search unavailable ({type(exc).__name__}): vector search only")
                log.warning(warnings[-1], exc_info=True)
        stage("search", t)

        # 5. Merge to the top 50.
        merged = fuse(ranked, pool)
        trace.update(vector_candidates=vector_total, keyword_candidates=keyword_total, merged=len(merged))
        if not merged:
            trace["final"] = []
            return [], trace

        # 6. Cross-encoder reranking down to the top k.
        t = time.perf_counter()
        try:
            scores = self.reranker.score(plan.search_query, [h["text"] for h in merged])
            for hit, score in zip(merged, scores):
                hit["score"] = score
            top = sorted(merged, key=lambda h: -h["score"])[:k]
            trace["reranker"] = self.s.reranker_model
        except Exception as exc:
            warnings.append(f"Reranker unavailable ({type(exc).__name__}: {str(exc)[:120]}): "
                            "used the merged vector + keyword order")
            log.warning(warnings[-1], exc_info=True)
            best = merged[0]["fused"] or 1.0
            for hit in merged:
                hit["score"] = hit["fused"] / best
            top = merged[:k]
            trace["reranker"] = None
        stage("rerank", t)

        # 7. Parent-child expansion.
        t = time.perf_counter()
        try:
            final = expand(top, self.store, self.s.parent_window)
        except Exception as exc:
            warnings.append(f"Parent expansion failed ({type(exc).__name__}): used the matched chunks only")
            log.warning(warnings[-1], exc_info=True)
            final = [{**h, "children": [h["id"]], "parent_chunks": 1} for h in top]
        stage("parent_expansion", t)

        trace["final"] = [{"doc": h["metadata"]["doc_name"], "pages": h["metadata"]["pages"],
                           "score": round(h["score"], 3), "found_by": h.get("found_by", {}),
                           "parent_chunks": h["parent_chunks"]} for h in final]
        return final, trace
