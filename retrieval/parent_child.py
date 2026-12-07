"""Parent-child retrieval.

Small chunks are best for FINDING the right passage; the model needs more around it to ANSWER. So each top chunk
(the child) is expanded into its parent: the same chunk plus its neighbours in reading order from the same
document. Hits whose parents touch are merged into one parent, so no text is sent twice.
"""
import re

from chunking.recursive_chunker import estimate_tokens

HEADER = re.compile(r"\A(?:Document: [^\n]*\n)?(?:Section: [^\n]*\n)?")


def split_header(text):
    """(the 'Document: / Section:' lines the chunker adds, the body)"""
    head = HEADER.match(text).group(0)
    return head, text[len(head):]


def join_overlap(left, right, minimum=40, maximum_words=300):
    """Join two consecutive chunks without repeating the overlap the chunker put between them.
    Compared word by word, because the same words can be separated by a space in one chunk and a newline in the other.
    Chunks split at a section boundary have no overlap; they are simply placed one after the other."""
    left_words = left.split()
    spans = [m.span() for m in re.finditer(r"\S+", right)]
    right_words = [right[a:b] for a, b in spans]
    for n in range(min(len(left_words), len(right_words), maximum_words), 0, -1):
        if left_words[-n:] == right_words[:n] and len(" ".join(right_words[:n])) >= minimum:
            return left + right[spans[n - 1][1]:]
    return left + "\n" + right


def _allowed_neighbour(chunk, anchor):
    """A neighbour joins a parent only if it continues the same material."""
    meta, base = chunk["metadata"], anchor["metadata"]
    if meta.get("content_type") == "toc" or meta.get("doc_id") != base.get("doc_id"):
        return False
    same_section = meta.get("section") == base.get("section")
    adjacent_page = meta.get("page_start", 0) - base.get("page_end", 0) <= 1 and \
        base.get("page_start", 0) - meta.get("page_end", 0) <= 1
    return same_section or adjacent_page


def expand(hits, store, window=1):
    """Replace each hit with its parent. `hits` must be best-first; the result is best-first too."""
    if window <= 0 or not hits:
        return [{**h, "children": [h["id"]], "parent_chunks": 1} for h in hits]

    # 1. Group hits of the same document whose windows overlap or touch.
    groups = []
    for hit in hits:
        index, doc = hit["metadata"]["chunk_index"], hit["metadata"]["doc_id"]
        for group in groups:
            if group["doc"] == doc and index - window <= group["high"] + window and index + window >= group["low"] - window:
                group["hits"].append(hit)
                group["low"], group["high"] = min(group["low"], index), max(group["high"], index)
                break
        else:
            groups.append({"doc": doc, "low": index, "high": index, "hits": [hit]})

    parents = []
    for group in groups:
        best = group["hits"][0]
        hit_indices = {h["metadata"]["chunk_index"]: h for h in group["hits"]}
        fetched = store.neighbours(group["doc"], range(group["low"] - window, group["high"] + window + 1))
        by_index = {c["metadata"]["chunk_index"]: c for c in fetched}
        # Hits themselves always stay; they are the matched text.
        for index, hit in hit_indices.items():
            by_index[index] = {"id": hit["id"], "text": hit["text"], "metadata": hit["metadata"]}
        # 2. Walk outwards from every hit, keeping only neighbours that continue the same material.
        keep = set(hit_indices)
        for index in sorted(hit_indices):
            for step in (-1, 1):
                anchor, position = by_index[index], index
                for _ in range(window):
                    position += step
                    chunk = by_index.get(position)
                    if not chunk or not _allowed_neighbour(chunk, anchor):
                        break
                    keep.add(position)
                    anchor = chunk
        # 3. Build the parent text, header once, bodies joined without repeating overlaps.
        ordered = [by_index[i] for i in sorted(keep)]
        header = split_header(best["text"])[0]
        text = ""
        for chunk in ordered:
            piece = split_header(chunk["text"])[1]
            text = join_overlap(text, piece) if text else piece
        starts = [c["metadata"]["page_start"] for c in ordered]
        ends = [c["metadata"]["page_end"] for c in ordered]
        pages = f"{min(starts)}-{max(ends)}" if max(ends) > min(starts) else str(min(starts))
        meta = {**best["metadata"], "page_start": min(starts), "page_end": max(ends), "pages": pages}
        parents.append({
            "id": best["id"], "text": header + text, "metadata": meta, "score": best["score"],
            "children": [h["id"] for h in group["hits"]], "parent_chunks": len(ordered),
            "found_by": best.get("found_by", {}),
            "tokens": estimate_tokens(text),
        })
    return sorted(parents, key=lambda p: -p["score"])
