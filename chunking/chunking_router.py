"""Route gateway output to a strategy, element by element, and attach metadata."""
import hashlib

from chunking.recursive_chunker import chunk_segments, estimate_tokens
from chunking.structural_chunker import chunk_structured
from chunking.table_chunker import chunk_table, merge_continuations

CHUNKER_VERSION = "3"
SMALL = 80  # tokens; smaller fragments retrieve badly on their own


def _route(el):
    if el["type"] in ("table", "toc", "key_value"):
        return el["type"]
    return "structural" if el.get("section_path") else "recursive"


def _runs(elements):
    run = []
    for el in elements:
        if run and _route(el) != _route(run[-1]):
            yield _route(run[-1]), run
            run = []
        run.append(el)
    if run:
        yield _route(run[-1]), run


def merge_small(chunks, limit):
    """Join stray fragments (labels, captions, form lines) to a neighbour. Tables and contents stay separate."""
    out = []
    for c in chunks:
        prev = out[-1] if out else None
        if (prev and not {prev["content_type"], c["content_type"]} & {"table", "toc"}
                and c["page_start"] - prev["page_end"] <= 1):
            a, b = estimate_tokens(prev["text"]), estimate_tokens(c["text"])
            if min(a, b) < SMALL and a + b <= limit:
                if b > a:
                    prev.update(content_type=c["content_type"], strategy=c["strategy"], section=c["section"])
                prev.update(text=prev["text"] + "\n" + c["text"], page_end=max(prev["page_end"], c["page_end"]),
                            ocr=prev["ocr"] or c["ocr"])
                continue
        out.append(dict(c))
    return out


def route_and_chunk(extraction, doc_id, settings):
    size, overlap = settings.chunk_tokens, settings.chunk_overlap
    raw = []
    for route, run in _runs(extraction["elements"]):
        ocr = any(e.get("ocr") for e in run)  # OCR text goes through the same strategies, flagged
        if route == "table":
            tables = [{**t, "adjacent": i > 0} for i, t in enumerate(run)]
            for table in merge_continuations(tables):
                raw += [{**c, "section": table.get("section_path", ""), "content_type": "table",
                         "strategy": "table", "ocr": ocr} for c in chunk_table(table, size)]
            continue
        if route == "structural":
            made, kind = chunk_structured(run, size, overlap), "section"
        else:
            made = chunk_segments([(e["text"], e["page"]) for e in run], size, overlap)
            made = [{**c, "section": run[0].get("section_path", "")} for c in made]
            kind = "paragraph" if route == "recursive" else route
        strategy = "structural" if route == "structural" else "recursive"
        raw += [{**c, "content_type": kind, "strategy": strategy, "ocr": ocr} for c in made]

    chunks = []
    for i, c in enumerate(merge_small(raw, size)):
        if len(c["text"].strip()) < 15:
            continue
        start, end = c["page_start"], c["page_end"]
        context = f"Document: {extraction['doc_name']}\n" + (f"Section: {c['section']}\n" if c["section"] else "")
        chunks.append({
            "id": hashlib.sha256(f"{doc_id}|{i}|{c['text']}".encode()).hexdigest()[:20],
            # The context header is embedded with the text so a clause that never names its Act is still findable.
            "text": context + c["text"],
            "metadata": {
                "doc_id": doc_id, "doc_name": extraction["doc_name"], "chunk_index": i,
                "page_start": start, "page_end": end, "pages": f"{start}-{end}" if end > start else str(start),
                "section": c["section"][:400], "content_type": c["content_type"], "strategy": c["strategy"],
                "ocr": bool(c["ocr"]), "doc_labels": ",".join(extraction["classification"]["labels"]),
            },
        })
    return chunks
