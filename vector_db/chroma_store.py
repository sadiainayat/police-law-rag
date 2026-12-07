"""Persistent ChromaDB collection plus a document registry for incremental ingestion."""
import sqlite3
import time
from contextlib import closing

import chromadb
from chromadb.config import Settings as ChromaSettings


class ChromaStore:
    def __init__(self, settings):
        self.s = settings
        settings.db_dir.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=str(settings.db_dir),
                                                settings=ChromaSettings(anonymized_telemetry=False))
        meta = {"hnsw:space": "cosine", "embedding_model": settings.embedding_model,
                "embedding_dim": settings.embedding_dim}
        self.collection = self.client.get_or_create_collection(settings.collection, metadata=meta,
                                                              embedding_function=None)
        have = self.collection.metadata or {}
        if (have.get("embedding_model"), have.get("embedding_dim")) != (settings.embedding_model,
                                                                      settings.embedding_dim):
            raise RuntimeError(
                f"Collection was built with {have.get('embedding_model')} ({have.get('embedding_dim')}d). "
                "Vectors from different models or sizes cannot be mixed: use a new COLLECTION or DB_DIR.")
        self.registry = settings.db_dir / "registry.sqlite"
        with closing(sqlite3.connect(self.registry)) as db, db:
            db.execute("""CREATE TABLE IF NOT EXISTS documents (
                collection TEXT, doc_id TEXT, doc_name TEXT, sha256 TEXT, signature TEXT, status TEXT,
                pages INTEGER, elements INTEGER, chunks INTEGER, labels TEXT, detail TEXT, updated REAL,
                PRIMARY KEY (collection, doc_id))""")

    # registry ------------------------------------------------------------
    def records(self):
        with closing(sqlite3.connect(self.registry)) as db:
            db.row_factory = sqlite3.Row
            rows = db.execute("SELECT * FROM documents WHERE collection=? ORDER BY doc_id", (self.s.collection,))
            return {r["doc_id"]: dict(r) for r in rows}

    def record(self, doc_id, **fields):
        row = {"doc_name": "", "sha256": "", "signature": "", "status": "", "pages": 0, "elements": 0,
               "chunks": 0, "labels": "", "detail": "", **fields}
        row.update(collection=self.s.collection, doc_id=doc_id, updated=time.time())
        columns, marks = ",".join(row), ",".join("?" * len(row))
        with closing(sqlite3.connect(self.registry)) as db, db:
            db.execute(f"INSERT OR REPLACE INTO documents ({columns}) VALUES ({marks})", list(row.values()))

    def forget(self, doc_id):
        self.delete_document(doc_id)
        with closing(sqlite3.connect(self.registry)) as db, db:
            db.execute("DELETE FROM documents WHERE collection=? AND doc_id=?", (self.s.collection, doc_id))

    # vectors -------------------------------------------------------------
    def delete_document(self, doc_id):
        self.collection.delete(where={"doc_id": doc_id})

    def replace_document(self, doc_id, chunks, vectors):
        self.delete_document(doc_id)
        step = self.client.get_max_batch_size()
        for i in range(0, len(chunks), step):
            part = chunks[i:i + step]
            self.collection.upsert(ids=[c["id"] for c in part], documents=[c["text"] for c in part],
                                   metadatas=[c["metadata"] for c in part], embeddings=vectors[i:i + step])

    def query(self, vector, top_k, where=None, where_document=None):
        res = self.collection.query(query_embeddings=[vector], n_results=top_k, where=where,
                                    where_document=where_document,
                                    include=["documents", "metadatas", "distances"])
        return [{"id": i, "text": d, "metadata": m, "score": 1 - dist}
                for i, d, m, dist in zip(res["ids"][0], res["documents"][0], res["metadatas"][0],
                                         res["distances"][0])]

    def count(self):
        return self.collection.count()

    # reading chunks back (keyword index, parent-child expansion) -----------
    def all_chunks(self, page=500):
        """Every stored chunk as {id, text, metadata}. Used to build the keyword index."""
        out, offset = [], 0
        while True:
            res = self.collection.get(include=["documents", "metadatas"], limit=page, offset=offset)
            if not res["ids"]:
                return out
            out += [{"id": i, "text": d, "metadata": m}
                    for i, d, m in zip(res["ids"], res["documents"], res["metadatas"])]
            offset += len(res["ids"])

    def neighbours(self, doc_id, indices):
        """Chunks of one document by chunk_index, in reading order."""
        wanted = sorted(set(indices))
        if not wanted:
            return []
        res = self.collection.get(where={"$and": [{"doc_id": doc_id}, {"chunk_index": {"$in": wanted}}]},
                                  include=["documents", "metadatas"])
        rows = [{"id": i, "text": d, "metadata": m}
                for i, d, m in zip(res["ids"], res["documents"], res["metadatas"])]
        return sorted(rows, key=lambda r: r["metadata"]["chunk_index"])

    def fingerprint(self):
        """Changes whenever a document is added, replaced or removed; lets caches know to rebuild."""
        with closing(sqlite3.connect(self.registry)) as db:
            row = db.execute("SELECT COUNT(*), COALESCE(MAX(updated), 0) FROM documents WHERE collection=?",
                             (self.s.collection,)).fetchone()
        return self.count(), row[0]
