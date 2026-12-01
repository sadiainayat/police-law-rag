"""PDF -> ordered elements with page numbers. Docling first, PyMuPDF text fallback, per page batch."""
import hashlib
import json
import logging
import re
from pathlib import Path

import pymupdf

from gateway.document_classifier import (attach_captions, classify_document, classify_element,
                                         mark_leader_pages, mark_toc)
from gateway.layout_analyzer import analyze_pages, assign_sections, is_garbled, normalise

log = logging.getLogger(__name__)
EXTRACTOR_VERSION = "4"  # bump when raw extraction changes (invalidates the Docling cache)
GATEWAY_VERSION = "2"  # bump when classification or section rules change (cache stays valid)
_converters = {}


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _converter(ocr, scale):
    """Docling model loading is slow, so build each of the two variants once."""
    if (ocr, scale) not in _converters:
        from docling.datamodel.base_models import InputFormat
        from docling.datamodel.pipeline_options import PdfPipelineOptions, RapidOcrOptions, TableFormerMode
        from docling.document_converter import DocumentConverter, PdfFormatOption

        opts = PdfPipelineOptions()
        opts.do_ocr = ocr
        if ocr:
            opts.ocr_options = RapidOcrOptions(force_full_page_ocr=True)
        opts.do_table_structure = True
        opts.table_structure_options.mode = TableFormerMode.FAST
        _converters[(ocr, scale)] = DocumentConverter(
            format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)})
    return _converters[(ocr, scale)]


def _table_element(item, doc, page):
    grid = item.data.grid
    if not grid:
        return None
    rows = [[normalise(c.text).replace("\n", " ") for c in row] for row in grid]
    header_count = 0
    for row in grid:
        if any(c.column_header for c in row):
            header_count += 1
        else:
            break
    header_count = header_count or 1
    if len(rows) <= header_count:
        header_count = 0
    header = [" / ".join(dict.fromkeys(r[i] for r in rows[:header_count] if r[i])) for i in range(len(rows[0]))]
    body = [r for r in rows[header_count:] if any(r)]
    if not body and not any(header):
        return None
    caption = normalise(item.caption_text(doc))
    markdown = "\n".join(" | ".join(r) for r in [header, *body])
    return {"type": "table", "page": page, "header": header, "rows": body, "caption": caption,
            "markdown": markdown, "text": ""}


def _docling_elements(path, first, last, ocr, scale):
    from docling.datamodel.base_models import ConversionStatus
    from docling_core.types.doc import TableItem

    result = _converter(ocr, scale).convert(path, page_range=(first, last), raises_on_error=False)
    if result.status not in (ConversionStatus.SUCCESS, ConversionStatus.PARTIAL_SUCCESS):
        raise RuntimeError(f"Docling status {result.status}: {[e.error_message for e in result.errors][:3]}")
    doc = result.document
    out = []
    for item, _ in doc.iterate_items():
        if not item.prov:
            continue
        page = item.prov[0].page_no
        label = str(getattr(item.label, "value", item.label))
        if label in ("page_header", "page_footer", "picture"):
            continue
        if isinstance(item, TableItem):
            element = _table_element(item, doc, page)
        else:
            text = normalise(getattr(item, "text", ""))
            if not text or re.fullmatch(r"(Page\s*)?\d+(\s*of\s*\d+)?", text, re.I):
                continue
            # Docling strips list markers into a separate field; statute section numbers live there.
            marker = (getattr(item, "marker", "") or "").strip()
            if label == "list_item" and re.match(r"^[\w\[(]", marker) and not text.startswith(marker):
                text = f"{marker} {text}"
            kind = {"section_header": "heading", "title": "heading", "list_item": "list_item",
                    "document_index": "toc"}.get(label, "paragraph")
            element = {"type": kind, "page": page, "text": text}
        if element:
            out.append(element)
    return out


def _pymupdf_elements(path, pages):
    out = []
    with pymupdf.open(path) as doc:
        for number in pages:
            for block in doc[number - 1].get_text("blocks", sort=True):
                text = normalise(block[4])
                if block[6] == 0 and len(text) > 1:
                    out.append({"type": "paragraph", "page": number, "text": text, "fallback": True})
    return out


def _batches(profiles, size):
    """Contiguous page runs that share the same OCR requirement."""
    run = []
    for p in profiles:
        if run and (p["needs_ocr"] != run[-1]["needs_ocr"] or len(run) >= size):
            yield run
            run = []
        run.append(p)
    if run:
        yield run


def _raw_extract(path, sha, settings, use_cache):
    """The slow part (layout model + OCR), cached on file content."""
    cache = settings.extracted_dir / f"{sha[:24]}_v{EXTRACTOR_VERSION}.json"
    if use_cache and cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    profiles = analyze_pages(path)
    elements, warnings = [], []
    for batch in _batches(profiles, settings.page_batch):
        first, last, ocr = batch[0]["page"], batch[-1]["page"], batch[0]["needs_ocr"]
        try:
            found = _docling_elements(path, first, last, ocr, settings.ocr_scale)
        except Exception as exc:  # one bad batch must not lose the document
            log.warning("Docling failed on %s pages %d-%d: %s", path.name, first, last, exc)
            warnings.append(f"pages {first}-{last}: Docling failed ({str(exc)[:200]})")
            found = []
        covered = {e["page"] for e in found}
        missing = [p["page"] for p in batch if p["page"] not in covered and p["native_chars"] >= 20]
        if missing:
            found += _pymupdf_elements(path, missing)
            warnings.append(f"pages {missing}: used the PyMuPDF text layer instead of Docling")
        if ocr:
            for e in found:
                e["ocr"] = True
        elements += found
    elements.sort(key=lambda e: e["page"])  # stable: keeps reading order inside a page
    raw = {"profiles": profiles, "elements": elements, "warnings": warnings}
    settings.extracted_dir.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
    return raw


def extract_document(path, settings, use_cache=True):
    path = Path(path)
    sha = file_sha256(path)
    raw = _raw_extract(path, sha, settings, use_cache)
    profiles, elements, warnings = raw["profiles"], raw["elements"], list(raw["warnings"])

    by_page = {}
    for e in elements:
        by_page.setdefault(e["page"], []).append(e.get("text") or e.get("markdown", ""))
    unsupported = sorted(page for page, texts in by_page.items() if is_garbled(" ".join(texts)))
    for page in unsupported:
        warnings.append(f"page {page}: NOT INDEXED, text is unreadable (broken font encoding or unsupported script)")
    urdu = [p["page"] for p in profiles if p["arabic_ratio"] > 0.3 and p["page"] not in unsupported]
    if urdu and not settings.index_urdu_text:
        warnings.append(f"pages {urdu}: NOT INDEXED, Urdu text layer is unreliable (digits can be wrong); "
                        "set INDEX_URDU_TEXT=true to include them")
        unsupported = sorted(unsupported + urdu)
    elif urdu:
        warnings.append(f"pages {urdu}: Urdu text indexed; verify numbers against the PDF")
    elements = [e for e in elements if e["page"] not in unsupported]
    for p in profiles:
        if p["page"] not in by_page:
            warnings.append(f"page {p['page']}: no text extracted (blank, photo, or unreadable scan)")
    if not elements:
        raise ValueError("no readable text on any page" + (" (unsupported encoding or script)" if unsupported else ""))

    elements = [classify_element(e) for e in elements]
    mark_toc(elements, len(profiles))
    mark_leader_pages(elements)
    attach_captions(elements)
    assign_sections(elements)
    return {"doc_name": path.name, "sha256": sha, "elements": elements,
            "classification": classify_document(elements, profiles, unsupported), "warnings": warnings}
