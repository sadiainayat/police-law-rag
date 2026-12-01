"""Deterministic classification at element, page and document level. No LLM calls."""
import re
from collections import Counter

KV_LINE = re.compile(r"^[A-Z(][^:\n]{1,45}:\s*\S.{0,120}$|_{4,}|\.{6,}\s*$")
SHORT_ENTRY = re.compile(r"^(?:\d{1,3}-?[A-Z]?\.|CHAPTER|PART|SCHEDULE|[IVXL]+\.)\s*\S")


def classify_element(el):
    """Refine Docling's label: detect key/value (form-like) blocks."""
    if el["type"] in ("paragraph", "list_item"):
        lines = [ln for ln in el["text"].split("\n") if ln.strip()]
        if lines and len(el["text"]) < 600 and sum(bool(KV_LINE.search(ln)) for ln in lines) / len(lines) >= 0.6:
            el["type"] = "key_value"
    return el


def mark_toc(elements, total_pages):
    """Contents pages would otherwise poison section tracking and outrank the real text in retrieval."""
    by_page = {}
    for el in elements:
        by_page.setdefault(el["page"], []).append(el)
    previous_was_toc = False
    for page in sorted(by_page):
        if page > max(12, total_pages * 0.15):
            break
        els = [e for e in by_page[page] if e["type"] != "table"]
        text = " ".join(e["text"] for e in els)
        entries = sum(1 for e in els if len(e["text"]) < 140 and SHORT_ENTRY.match(e["text"]))
        statute_body = ".—" in text or ".―" in text
        listy = len(els) >= 8 and entries / len(els) >= 0.55 and not statute_body
        titled = "CONTENTS" in text[:400].upper() and not statute_body
        tables = [e for e in by_page[page] if e["type"] == "table"]
        # A contents table has a "page"/"contents" column; a continuation page of a list stays contents.
        is_toc = listy or (titled and (entries >= 3 or tables)) or (previous_was_toc and entries >= 3
                                                                    and not statute_body)
        if is_toc:
            for e in by_page[page]:
                if e["type"] == "table":
                    e["text"] = e["markdown"]
                e["type"] = "toc"
        previous_was_toc = is_toc
    return elements


LEADER = re.compile(r"\.{8,}[\s|]*\d{1,4}\b")


def mark_leader_pages(elements):
    """Lists of contents/tables with dot leaders are navigation, even when the layout model calls them tables."""
    hits = Counter()
    for e in elements:
        hits[e["page"]] += len(LEADER.findall(e.get("markdown") or e.get("text", "")))
    for e in elements:
        if hits[e["page"]] >= 3:
            if e["type"] == "table":
                e["text"] = e["markdown"]
            e["type"] = "toc"
    return elements


def attach_captions(elements):
    """A table without a caption takes the nearest "Table x.y ..." line above it on the same page."""
    last = {}
    for e in elements:
        if e["type"] == "table":
            if not e.get("caption"):
                e["caption"] = last.get(e["page"], "")
        elif re.match(r"^\s*(table|statement|annexure|schedule)\b", e.get("text", ""), re.I) and len(e["text"]) < 200:
            last[e["page"]] = e["text"]
    return elements


def _size(el):
    return len(el.get("markdown") if el["type"] == "table" else el.get("text", ""))


def classify_pages(elements, page_profiles):
    by_page = {}
    for e in elements:
        by_page.setdefault(e["page"], []).append(e)
    pages = []
    for prof in page_profiles:
        els = by_page.get(prof["page"], [])
        chars = Counter()
        for e in els:
            chars[e["type"]] += _size(e)
        labels = set()
        if prof["scanned"]:
            labels.add("scanned")
        if chars["table"]:
            labels.add("table")
        if chars["paragraph"] + chars["list_item"] > 200:
            labels.add("paragraph")
        if any(e["type"] == "heading" or e.get("section_number") for e in els):
            labels.add("sectioned")
        if chars["key_value"]:
            labels.add("key_value")
        if chars["toc"]:
            labels.add("toc")
        if not els:
            labels.add("no_text")
        pages.append({**prof, "labels": sorted(labels), "elements": len(els),
                      "dominant": chars.most_common(1)[0][0] if chars else None})
    return pages


def classify_document(elements, page_profiles, unsupported_pages=()):
    """A document gets every label it earns, never a single category."""
    pages = classify_pages(elements, page_profiles)
    n = max(len(pages), 1)
    counts = Counter(e["type"] for e in elements)
    chars = Counter()
    for e in elements:
        chars[e["type"]] += _size(e)
    total = max(sum(chars.values()), 1)
    numbered = sum(1 for e in elements if e.get("section_number"))
    scanned = sum(p["scanned"] for p in pages)

    labels = []
    if (chars["paragraph"] + chars["list_item"]) / total >= 0.25:
        labels.append("paragraph")
    if counts["table"]:
        labels.append("table")
    if numbered >= 3 or counts["heading"] >= max(3, n * 0.3):
        labels.append("sectioned")
    if counts["key_value"] >= 3 or chars["key_value"] / total >= 0.15:
        labels.append("key_value")
    content_kinds = len(labels)
    if scanned:
        labels.append("scanned")
    if content_kinds >= 2 or 0 < scanned < n:
        labels.append("hybrid")
    if unsupported_pages:
        labels.append("unsupported_text")

    return {
        "labels": labels,
        "page_count": len(pages),
        "scanned_pages": scanned,
        "unsupported_pages": list(unsupported_pages),
        "pages_without_text": [p["page"] for p in pages if "no_text" in p["labels"]],
        "urdu_pages": [p["page"] for p in pages if p["arabic_ratio"] > 0.3],
        "element_counts": dict(counts),
        "numbered_sections": numbered,
        "pages": pages,
    }
