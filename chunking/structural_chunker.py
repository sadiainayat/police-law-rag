"""Keep headings with their content and carry the section hierarchy into every chunk."""
from chunking.recursive_chunker import chunk_segments, estimate_tokens


def group_by_section(elements):
    groups = []
    for el in elements:
        path = el.get("section_path", "")
        if groups and groups[-1]["path"] == path:
            groups[-1]["elements"].append(el)
        else:
            groups.append({"path": path, "elements": [el]})
    # A group holding only headings belongs with whatever follows it.
    merged, pending = [], []
    for g in groups:
        if all(e["type"] == "heading" for e in g["elements"]):
            pending += g["elements"]
            continue
        g["elements"] = pending + g["elements"]
        pending = []
        merged.append(g)
    if pending:
        if merged:
            merged[-1]["elements"] += pending
        else:
            merged.append({"path": pending[-1].get("section_path", ""), "elements": pending})
    return merged


def chunk_structured(elements, chunk_tokens, overlap_tokens):
    """Short neighbouring sections share a chunk; long sections are split recursively within themselves."""
    chunks, buffer, size = [], [], 0

    def flush():
        nonlocal buffer, size
        if not buffer:
            return
        paths = [g["path"] for g in buffer if g["path"]]
        path = paths[0] if paths else ""
        if len(set(paths)) > 1:
            path = f"{paths[0]} … {paths[-1].split(' > ')[-1]}"
        segments = [(e["text"], e["page"]) for g in buffer for e in g["elements"]]
        chunks.extend({**c, "section": path} for c in chunk_segments(segments, chunk_tokens, overlap_tokens))
        buffer, size = [], 0

    for g in group_by_section(elements):
        cost = sum(estimate_tokens(e["text"]) for e in g["elements"])
        same_chapter = not buffer or size < 60 or buffer[0]["path"].split(" > ")[0] == g["path"].split(" > ")[0]
        if size + cost > chunk_tokens or not same_chapter:
            flush()
        buffer.append(g)
        size += cost
    flush()
    return chunks
