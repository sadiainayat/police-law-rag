"""Orchestration: discover -> extract -> classify -> chunk -> embed -> store, one document at a time."""
import json
import logging
from pathlib import Path

from chunking.chunking_router import CHUNKER_VERSION, route_and_chunk
from embeddings.embedding_generator import EmbeddingGenerator, QuotaExhausted
from gateway.pdf_extractor import EXTRACTOR_VERSION, GATEWAY_VERSION, extract_document, file_sha256
from generation.answer_generator import AnswerGenerator
from guardrails.rules import check_question, find_injection
from retrieval.hybrid_retriever import AdvancedRetriever
from retrieval.retriever import Retriever
from vector_db.chroma_store import ChromaStore

log = logging.getLogger(__name__)


def discover(input_dir):
    return sorted(p for p in Path(input_dir).rglob("*") if p.is_file() and p.suffix.lower() == ".pdf")


def doc_id_for(path, root):
    path, root = Path(path).resolve(), Path(root).resolve()
    return path.relative_to(root).as_posix() if path.is_relative_to(root) else path.name


class RAGPipeline:
    def __init__(self, settings, embedder=None, generator=None):
        self.s = settings
        self.store = ChromaStore(settings)
        self.embedder = embedder or EmbeddingGenerator(settings)
        self.generator = generator or AnswerGenerator(settings)
        if settings.retriever == "basic":
            self.retriever = Retriever(self.store, self.embedder, settings)
        else:  # the same Ministral client that writes answers also classifies and rewrites queries
            self.retriever = AdvancedRetriever(self.store, self.embedder, settings, llm=self.generator)

    def signature(self):
        return f"e{EXTRACTOR_VERSION}-g{GATEWAY_VERSION}-c{CHUNKER_VERSION}-{self.s.chunk_tokens}-{self.s.chunk_overlap}-u{int(self.s.index_urdu_text)}"

    def ingest(self, files=None, progress=None):
        """Returns {status: [doc_id]}. A failing document is recorded and the run continues."""
        files = [Path(f) for f in files] if files is not None else discover(self.s.input_dir)
        report = {k: [] for k in ("ingested", "unchanged", "duplicate", "failed", "pending")}
        for i, path in enumerate(files):
            doc_id = doc_id_for(path, self.s.input_dir)
            if progress:
                progress(i, len(files), doc_id)
            try:
                report[self._ingest_one(path, doc_id)].append(doc_id)
            except QuotaExhausted as exc:
                log.error("Bedrock quota exhausted. Run ingest again later; cached work is kept. %s", exc)
                report["pending"] = [doc_id_for(f, self.s.input_dir) for f in files[i:]]
                break
            except Exception as exc:
                log.error("Failed to ingest %s: %s", doc_id, exc, exc_info=log.isEnabledFor(logging.DEBUG))
                old = self.store.records().get(doc_id, {})
                # No signature is stored, so the next run retries this document.
                self.store.record(doc_id, doc_name=path.name, status="failed", chunks=old.get("chunks", 0),
                                  detail=str(exc)[:500])
                report["failed"].append(doc_id)
        if progress:
            progress(len(files), len(files), "done")
        return report

    def _ingest_one(self, path, doc_id):
        sha = file_sha256(path)
        records = self.store.records()
        old = records.get(doc_id)
        if old and old["sha256"] == sha and old["signature"] == self.signature() and old["status"] == "ingested":
            return "unchanged"
        twin = next((r for k, r in records.items()
                     if k != doc_id and r["sha256"] == sha and r["status"] == "ingested"), None)
        if twin:
            self.store.delete_document(doc_id)
            self.store.record(doc_id, doc_name=path.name, sha256=sha, signature=self.signature(),
                              status="duplicate", detail=f"same content as {twin['doc_id']}")
            return "duplicate"

        extraction = extract_document(path, self.s)
        chunks = route_and_chunk(extraction, doc_id, self.s)
        if not chunks:
            raise ValueError("no chunks produced")
        for c in chunks:
            c["metadata"]["embedding_model"] = self.s.embedding_model
        if self.s.guardrails and (suspicious := [c for c in chunks if find_injection(c["text"])]):
            # The text is stored as it is; it is neutralised on the way into the prompt. This records that it is there.
            note = (f"{len(suspicious)} passage(s) contain instruction-like text (pages "
                    f"{', '.join(sorted({c['metadata']['pages'] for c in suspicious})[:8])}): possible prompt injection")
            extraction["warnings"].insert(0, note)
            log.warning("%s: %s", doc_id, note)
        vectors = self.embedder.embed_documents([c["text"] for c in chunks])
        self.store.replace_document(doc_id, chunks, vectors)  # only after every embedding succeeded
        info = extraction["classification"]
        self.store.record(doc_id, doc_name=path.name, sha256=sha, signature=self.signature(), status="ingested",
                          pages=info["page_count"], elements=len(extraction["elements"]), chunks=len(chunks),
                          labels=",".join(info["labels"]), detail=json.dumps(extraction["warnings"])[:4000])
        log.info("Ingested %s: %d elements, %d chunks", doc_id, len(extraction["elements"]), len(chunks))
        return "ingested"

    def prune(self):
        """Remove documents whose source file no longer exists."""
        present = {doc_id_for(p, self.s.input_dir) for p in discover(self.s.input_dir)}
        gone = [d for d in self.store.records() if d not in present]
        for doc_id in gone:
            self.store.forget(doc_id)
        return gone

    def ask(self, question, top_k=None, documents=None, content_types=None):
        if self.s.guardrails:  # checked before any model call, so a refused question costs nothing
            allowed, question, reason = check_question(question, self.s.max_question_chars)
            if not allowed:
                log.warning("Question refused: %s", reason)
                return {"answer": f"I can't process that question because {reason}. Please ask about the content of the "
                                  "police and legal documents.",
                        "sources": [], "found": False, "model": "none", "blocked": True, "retrieved": [],
                        "warning": f"Blocked by guardrails: {reason}.", "trace": {"retriever": "blocked", "warnings": []}}
        hits, trace = self.retriever.retrieve_with_trace(question, top_k, documents, content_types)
        result = self.generator.answer(question, hits)
        # Problems found while retrieving (a model that was down, a reranker that did not load) must reach the user.
        notes = [*trace.get("warnings", []), *([result["warning"]] if result.get("warning") else [])]
        if notes:
            result["warning"] = " | ".join(notes)
        return {**result, "retrieved": hits, "trace": trace}
