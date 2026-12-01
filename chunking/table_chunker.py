"""Row-wise table chunking: headers repeat in every chunk; a row is only cut if it alone is too big."""
from chunking.recursive_chunker import estimate_tokens, split_text


def merge_continuations(tables):
    """Join a table that continues onto the next page (same width, repeated or empty header)."""
    merged = []
    for t in tables:
        prev = merged[-1] if merged else None
        if (prev and t.get("adjacent") and t["page"] == prev["page_end"] + 1
                and len(t["header"]) == len(prev["header"])
                and (t["header"] == prev["header"] or not any(t["header"]))):
            prev["row_pages"] += [t["page"]] * len(t["rows"])
            prev["rows"] += t["rows"]
            prev["page_end"] = t["page"]
            continue
        merged.append({**t, "rows": list(t["rows"]), "row_pages": [t["page"]] * len(t["rows"]),
                       "page_end": t["page"]})
    return merged


def _line(cells):
    return "| " + " | ".join(c.replace("|", "/") for c in cells) + " |"


def chunk_table(table, chunk_tokens):
    header = [h or f"column {i + 1}" for i, h in enumerate(table["header"])]
    head = _line(header) + "\n" + _line(["---"] * len(header))
    title = f"Table: {table['caption']}\n" if table.get("caption") else ""
    budget = chunk_tokens - estimate_tokens(title + head)
    if budget < chunk_tokens // 4:  # very wide header: describe rows as "column: value" text instead
        head, budget = "", chunk_tokens - estimate_tokens(title)

    chunks, lines, pages, size = [], [], [], 0

    def flush():
        nonlocal lines, pages, size
        if lines:
            body = "\n".join(lines)
            chunks.append({"text": title + (head + "\n" if head else "") + body,
                           "page_start": min(pages), "page_end": max(pages)})
        lines, pages, size = [], [], 0

    rows = table["rows"] or [header]
    row_pages = table.get("row_pages") or [table["page"]] * len(rows)
    for row, page in zip(rows, row_pages):
        described = [f"{h}: {v}" for h, v in zip(header, row) if v]
        line = _line(row) if head else "; ".join(described)
        cost = estimate_tokens(line)
        if cost > budget:
            flush()
            for piece in split_text("\n".join(described), max(budget, 50)):
                chunks.append({"text": title + piece, "page_start": page, "page_end": page})
            continue
        if size + cost > budget:
            flush()
        lines.append(line)
        pages.append(page)
        size += cost
    flush()
    return chunks
