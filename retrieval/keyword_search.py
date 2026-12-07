"""Keyword search (BM25) over the stored chunks.

Dense vectors are weak on exact tokens such as "489-F", "Section 379" or a name; BM25 is strong on them. The two
are merged later. The index is built in memory from ChromaDB and rebuilt whenever ingestion changes the collection.
"""
import heapq
import math
import re
import threading
from collections import Counter, defaultdict

TOKEN = re.compile(r"[a-z0-9]+(?:[-'][a-z0-9]+)*")
# Only words that carry no meaning for legal search. "shall", "may", "not" are kept on purpose: they change meaning.
STOPWORDS = frozenset("a an the of to in on for and or is are was were be been by with as at from that this these "
                      "those which who whom what when where how does do did it its into than then there their "
                      "his her they them".split())


def tokenize(text):
    """Lower-case words and numbers. "489-F" is kept whole and also as "489" and "f" so either form matches."""
    tokens = []
    for token in TOKEN.findall(text.lower().replace("’", "'")):
        if "-" in token:
            tokens.append(token)
            tokens += [p for p in token.split("-") if p.isdigit() or len(p) >= 2]
        elif token not in STOPWORDS:
            tokens.append(token)
    return tokens


class BM25Index:
    def __init__(self, chunks, k1=1.5, b=0.75):
        self.chunks, self.k1, self.b = chunks, k1, b
        self.lengths, self.postings = [], defaultdict(list)
        for i, chunk in enumerate(chunks):
            counts = Counter(tokenize(chunk["text"]))
            self.lengths.append(sum(counts.values()))
            for term, tf in counts.items():
                self.postings[term].append((i, tf))
        self.average = sum(self.lengths) / max(1, len(self.lengths))
        n = len(chunks)
        self.idf = {t: math.log(1 + (n - len(p) + 0.5) / (len(p) + 0.5)) for t, p in self.postings.items()}

    def search(self, query, k, allow=None):
        scores = defaultdict(float)
        for term in set(tokenize(query)):
            idf = self.idf.get(term)
            if idf is None:
                continue
            for i, tf in self.postings[term]:
                if allow and not allow(self.chunks[i]):
                    continue
                norm = 1 - self.b + self.b * self.lengths[i] / (self.average or 1)
                scores[i] += idf * tf * (self.k1 + 1) / (tf + self.k1 * norm)
        return [{**self.chunks[i], "score": score} for i, score in heapq.nlargest(k, scores.items(), key=lambda x: x[1])]


class KeywordSearch:
    """BM25 over the whole collection, with the same metadata filters as the vector search."""

    def __init__(self, store):
        self.store = store
        self._index, self._stamp = None, None
        self._lock = threading.Lock()

    def index(self):
        with self._lock:
            stamp = self.store.fingerprint()
            if self._index is None or stamp != self._stamp:
                self._index = BM25Index(self.store.all_chunks())
                self._stamp = stamp
            return self._index

    def search(self, query, k, documents=None, content_types=None):
        names, types = set(documents or ()), set(content_types or ())

        def allow(chunk):
            meta = chunk["metadata"]
            if names and meta.get("doc_name") not in names:
                return False
            # Same rule as the vector search: contents pages match everything and answer nothing.
            return meta.get("content_type") in types if types else meta.get("content_type") != "toc"

        return self.index().search(query, k, allow)
