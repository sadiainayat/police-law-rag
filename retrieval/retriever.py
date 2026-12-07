"""Dense retrieval with two targeted extra passes: exact section numbers and tables."""
import re

SECTION_REF = re.compile(r"\b(?:section|sec\.|article|art\.|s\.)\s*(\d{1,3}(?:-?[A-Za-z]{1,2})?)\b", re.I)
TABLE_HINT = re.compile(r"\b(table|how many|number of|total|percentage|per ?cent|rate|statistics|figures?|"
                        r"schedule|compare|ratio|population|year[- ]wise|\d{4}-\d{2})\b", re.I)


class Retriever:
    def __init__(self, store, embedder, settings):
        self.store, self.embedder, self.s = store, embedder, settings

    @staticmethod
    def _where(documents, content_types):
        clauses = []
        if documents:
            clauses.append({"doc_name": {"$in": list(documents)}})
        if content_types:
            clauses.append({"content_type": {"$in": list(content_types)}})
        else:
            clauses.append({"content_type": {"$ne": "toc"}})  # contents pages match everything, answer nothing
        return clauses[0] if len(clauses) == 1 else {"$and": clauses}

    def retrieve_with_trace(self, query, top_k=None, documents=None, content_types=None):
        """Same interface as AdvancedRetriever, so the pipeline can use either."""
        return self.retrieve(query, top_k, documents, content_types), {"retriever": "basic", "warnings": []}

    def retrieve(self, query, top_k=None, documents=None, content_types=None):
        if not query or not query.strip():
            raise ValueError("Query is empty")
        k = top_k or self.s.top_k
        vector = self.embedder.embed_query(query.strip())
        where = self._where(documents, content_types)

        reserved = []
        for number in dict.fromkeys(n.upper() for n in SECTION_REF.findall(query)):
            # Embeddings are weak on bare numbers, so also require the literal "379. " in the chunk.
            reserved += self.store.query(vector, max(2, k // 2), where=where,
                                         where_document={"$contains": f"{number}. "})
        if TABLE_HINT.search(query) and not content_types:
            reserved += self.store.query(vector, max(2, k // 3), where=self._where(documents, ["table"]))

        chosen = {}
        for hit in reserved[:max(1, k * 2 // 3)] + self.store.query(vector, k, where=where):
            if len(chosen) < k:
                chosen.setdefault(hit["id"], hit)
        return sorted(chosen.values(), key=lambda h: -h["score"])
