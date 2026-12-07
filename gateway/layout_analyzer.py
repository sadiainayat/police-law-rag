"""Page-level layout signals (PyMuPDF, cheap) and heading hierarchy for extracted elements."""
import re
import unicodedata

import pymupdf

ARABIC = re.compile(r"[؀-ۿݐ-ݿﭐ-﷿ﹰ-﻿]")


def analyze_pages(path):
    """One profile per page. Decides which pages need OCR before Docling runs."""
    pages = []
    with pymupdf.open(path) as doc:
        if doc.needs_pass:
            raise ValueError("PDF is password protected")
        for number, page in enumerate(doc, 1):
            text = page.get_text().strip()
            area = abs(page.rect) or 1
            coverage = min(1.0, sum(abs(pymupdf.Rect(i["bbox"]) & page.rect) for i in page.get_image_info()) / area)
            scanned = len(text) < 80 and coverage > 0.3
            # Text converted to vector outlines has neither a text layer nor images. Such pages often keep only a
            # running header and page number as real text (KP Police Act 2017: about 60 characters on a full page
            # of outlined body text), so the limit has to be above a header, not just near zero.
            outlined = len(text) < 150 and coverage <= 0.3 and len(page.get_drawings()) > 200
            pages.append({
                "page": number,
                "native_chars": len(text),
                "image_coverage": round(coverage, 2),
                "scanned": scanned,
                "needs_ocr": scanned or outlined,
                "arabic_ratio": round(len(ARABIC.findall(text)) / max(len(text), 1), 2),
            })
    return pages


CHAPTER = re.compile(r"^(CHAPTER|PART|SCHEDULE)\b", re.I)
# Statute sections look like "379. Punishment for theft.—" (optionally after a footnote marker "1[").
# Requiring the dash keeps ordinary numbered paragraphs (judgments, lists) from matching.
SECTION = re.compile(
    r"^(?:\d{0,2}\[)?\s*(\d{1,3}(?:-?[A-Z]{1,2})?)\.\s+([A-Z\"“'\[(][^—―\n]{2,160}?)"
    r"\s*(?:[.:]\s*[—―–-]|[—―])"
)
# Pakistan Code style has no dash: "379. Punishment for theft. Whoever commits theft..." This is only safe in
# documents with a contents section, otherwise any numbered paragraph would look like a statute section.
PLAIN_SECTION = re.compile(
    r"^(?:\d{0,2}\[)?\s*(\d{1,3}(?:-?[A-Z]{1,2})?)\.\s+([A-Z\"“'\[][^\n]{2,110}?)\.\s+(?=\(?[\dA-Z\[“\"])"
)
# Headings that belong inside the current section rather than starting a new one.
INNER_HEADING = re.compile(r"^(illustrations?|explanations?|exceptions?|provisos?|provided)\b", re.I)
WORDLIKE = re.compile(r"^(?=[A-Za-z]*[aeiouyAEIOUY])[A-Za-z]{2,}$|^[aAI]$|^[A-Z]{2,6}$|\d|^[\u0600-\u06ff]{2,}$")


def is_garbled(text):
    """True for text layers with broken font encodings (common in legacy Urdu PDFs) and for junk OCR."""
    tokens = [t.strip(".,;:!?()[]{}\"'“”‘’|-_/*") for t in text.split()]
    tokens = [t for t in tokens if t]
    if len(tokens) < 30:
        return False
    return sum(bool(WORDLIKE.search(t)) for t in tokens) / len(tokens) < 0.55


def normalise(text):
    # NFKC folds Arabic presentation forms (common in Urdu PDFs) and ligatures into searchable characters.
    text = unicodedata.normalize("NFKC", text or "")
    return re.sub(r"[ \t ]+", " ", text).strip()


def assign_sections(elements):
    """Annotate each element with `section_path` (chapter > heading > numbered section)."""
    chapter = heading = section = ""
    statute = any(el["type"] == "toc" for el in elements)
    for el in elements:
        if el["type"] == "toc":
            el["section_path"] = "Contents"
            continue
        if el["type"] != "table":
            text = el["text"]
            first = text.split("\n", 1)[0]
            match = SECTION.match(first) or (statute and PLAIN_SECTION.match(first))
            if CHAPTER.match(first) and len(first) < 90 and (first.isupper() or el["type"] == "heading"):
                chapter, heading, section = first, "", ""
                el["type"] = "heading"
            elif match:
                section = f"{match.group(1)}. {match.group(2).strip(' .')}"
                el["section_number"] = match.group(1)
            elif el["type"] == "heading" and len(text) < 200 and not INNER_HEADING.match(text):
                heading, section = text, ""
        el["section_path"] = " > ".join(p for p in (chapter, heading, section) if p)
    return elements
