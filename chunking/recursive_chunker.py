"""Recursive splitting with overlap. Input is (text, page) segments so every chunk keeps page numbers."""
import math
import re

SEPARATORS = [r"\n\s*\n", r"\n", r"(?<=[.!?۔])\s+", r"(?<=[;:])\s+", r"\s+"]


def estimate_tokens(text):
    """Conservative offline estimate: digits and non-Latin script cost far more tokens than English prose."""
    digits = sum(c.isdigit() for c in text)
    other = sum(ord(c) > 127 for c in text)
    return math.ceil((len(text) - digits - other) / 4 + digits / 2 + other / 1.5)


def split_text(text, max_tokens, level=0):
    """Split at the coarsest boundary that makes every piece fit."""
    if estimate_tokens(text) <= max_tokens or len(text) < 2:
        return [text]
    if level >= len(SEPARATORS):
        mid = len(text) // 2
        return split_text(text[:mid], max_tokens, level) + split_text(text[mid:], max_tokens, level)
    parts = [p for p in re.split(SEPARATORS[level], text) if p.strip()]
    if len(parts) < 2:
        return split_text(text, max_tokens, level + 1)
    return [piece for part in parts for piece in split_text(part, max_tokens, level + 1)]


def _tail(text, tokens):
    kept = []
    for word in reversed(text.split()):
        if estimate_tokens(" ".join([word, *kept])) > tokens:
            break
        kept.insert(0, word)
    return " ".join(kept)


def chunk_segments(segments, chunk_tokens, overlap_tokens):
    """segments: [(text, page)]. Returns [{text, page_start, page_end}]."""
    # Units are capped at a quarter chunk so chunks fill up well and overlap lands on sentence boundaries.
    units = []
    for text, page in segments:
        for piece in split_text(text, max(chunk_tokens // 4, 1)):
            units.append((piece, page, estimate_tokens(piece)))

    chunks, current, size, fresh = [], [], 0, False

    def emit():
        pages = [u[1] for u in current]
        chunks.append({"text": "\n".join(u[0] for u in current), "page_start": min(pages), "page_end": max(pages)})

    for unit in units:
        if fresh and size + unit[2] > chunk_tokens:
            emit()
            carried, used = [], 0
            for prev in reversed(current):
                if used + prev[2] > overlap_tokens:
                    tail = _tail(prev[0], overlap_tokens - used)
                    if tail:
                        carried.insert(0, (tail, prev[1], estimate_tokens(tail)))
                    break
                carried.insert(0, prev)
                used += prev[2]
            current = carried
            size = sum(u[2] for u in current)
            while current and size + unit[2] > chunk_tokens:
                size -= current.pop(0)[2]
            fresh = False
        current.append(unit)
        size += unit[2]
        fresh = True
    if fresh:
        emit()
    return chunks
