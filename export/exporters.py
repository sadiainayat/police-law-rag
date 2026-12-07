"""Turn one answered question into a PDF, Word, Excel or CSV file (returned as bytes).

Every format carries the same things: question, answer, cited sources with pages, model, time, any warning, and a
reminder to check the cited pages. A warning shown on screen must not get lost when the answer leaves the app.
"""
import csv
import html
import io
import re
from datetime import datetime

from export.branding import COMPANY_NAME, NAVY, POLICE_NAME, PURPLE, RED, TITLE, aspect, logo_path

# The crest appears on exported files, so they must say plainly that they are not official police records.
DISCLAIMER = ("Generated from the ingested documents by an AI model. Check the cited pages before relying on this. "
              f"This is not an official {POLICE_NAME} record.")

# Control characters that OCR text can contain and that Word and Excel files cannot hold.
ILLEGAL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
INLINE = re.compile(r"(\*\*.+?\*\*|(?<![\*\w])\*[^*\n]+?\*(?![\*\w]))")


def clean(value):
    return ILLEGAL.sub("", str(value if value is not None else ""))


def parse_blocks(markdown):
    """The small part of Markdown the model uses: headings, bullet and numbered lines, tables, paragraphs."""
    blocks, table = [], []
    for line in clean(markdown).splitlines():
        stripped = line.strip()
        if stripped.startswith("|") and stripped.endswith("|") and len(stripped) > 1:
            cells = [c.strip() for c in stripped[1:-1].split("|")]
            if not all(re.fullmatch(r":?-{2,}:?", c) for c in cells):  # skip the |---|---| separator
                table.append(cells)
            continue
        if table:
            blocks.append(("table", table, 0))
            table = []
        if not stripped or re.fullmatch(r"[-*_]{3,}", stripped):
            continue
        level = min(2, (len(line) - len(line.lstrip())) // 2)
        if match := re.match(r"#{1,6}\s+(.*)", stripped):
            blocks.append(("heading", match.group(1), 0))
        elif match := re.match(r"[-*+•]\s+(.*)", stripped):
            blocks.append(("bullet", match.group(1), level))
        elif match := re.match(r"(\d{1,3}[.)])\s+(.*)", stripped):
            blocks.append(("number", f"{match.group(1)} {match.group(2)}", level))  # keep the model's own numbering
        else:
            blocks.append(("paragraph", stripped, 0))
    if table:
        blocks.append(("table", table, 0))
    return blocks


def inline_runs(text):
    """[(text, bold, italic)] for **bold** and *italic*."""
    runs = []
    for part in INLINE.split(text):
        if part.startswith("**") and part.endswith("**") and len(part) > 4:
            runs.append((part[2:-2], True, False))
        elif part.startswith("*") and part.endswith("*") and len(part) > 2:
            runs.append((part[1:-1], False, True))
        elif part:
            runs.append((part, False, False))
    return runs


def plain(text):
    return "".join(t for t, _, _ in inline_runs(text))


def plain_lines(markdown):
    """The answer as readable text lines, for CSV and Excel."""
    lines = []
    for kind, content, level in parse_blocks(markdown):
        if kind == "table":
            lines += [" | ".join(plain(c) for c in row) for row in content]
        else:
            lines.append("  " * level + ("• " if kind == "bullet" else "") + plain(content))
    return lines


def _details(turn):
    return {
        "question": clean(turn.get("question")),
        "answer": clean(turn.get("answer")),
        "sources": turn.get("sources") or [],
        "model": clean(turn.get("model") or "none"),
        "warning": clean(turn.get("warning")),
        "asked_at": clean(turn.get("asked_at") or datetime.now().strftime("%Y-%m-%d %H:%M")),
    }


def _source_text(source):
    return f"[{source['label']}] {clean(source['document'])} (page {source['pages']})"


# ---- PDF --------------------------------------------------------------------------------------------------------

def _html_inline(text):
    out = []
    for part, bold, italic in inline_runs(text):
        safe = html.escape(part)
        out.append(f"<b>{safe}</b>" if bold else f"<i>{safe}</i>" if italic else safe)
    return "".join(out)


def _html_answer(markdown):
    out = []
    for kind, content, level in parse_blocks(markdown):
        if kind == "table":
            rows = "".join("<tr>" + "".join(f"<td>{_html_inline(c)}</td>" for c in row) + "</tr>" for row in content)
            out.append(f"<table>{rows}</table>")
        elif kind == "heading":
            out.append(f"<h3>{_html_inline(content)}</h3>")
        elif kind in ("bullet", "number"):
            mark = "• " if kind == "bullet" else ""
            out.append(f'<p style="margin-left:{14 + 18 * level}px">{mark}{_html_inline(content)}</p>')
        else:
            out.append(f"<p>{_html_inline(content)}</p>")
    return "".join(out)


def to_pdf(turn):
    import pymupdf

    d = _details(turn)
    sources = "".join(f"<p>{html.escape(_source_text(s))}</p>" for s in d["sources"]) or "<p>No sources cited.</p>"
    warning = f'<p class="warning"><b>Warning:</b> {html.escape(d["warning"])}</p>' if d["warning"] else ""
    body = (f'<p class="meta">{html.escape(d["asked_at"])} &#183; model: {html.escape(d["model"])}</p>'
            f"<h2>Question</h2><p>{html.escape(d['question'])}</p>"
            f"<h2>Answer</h2>{_html_answer(d['answer'])}{warning}"
            f"<h2>Sources</h2>{sources}"
            f'<p class="meta">{html.escape(DISCLAIMER)}</p>')
    css = ("body {font-family: sans-serif; font-size: 11px; line-height: 1.4;} h1 {font-size: 18px; color: #2a0a8f;}"
           "h2 {font-size: 13px; color: #2a0a8f; margin-top: 14px;} h3 {font-size: 12px;} p {margin: 3px 0;}"
           ".meta {color: #666666; font-size: 9px; margin-top: 8px;} .warning {color: #9a3412; margin-top: 8px;}"
           "td {border: 1px solid #999999; padding: 3px;}")
    story = pymupdf.Story(html=body, user_css=css)
    buffer = io.BytesIO()
    writer = pymupdf.DocumentWriter(buffer)
    page = pymupdf.paper_rect("a4")
    frame = page + (50, 112, -50, -58)  # room for the logo header and the footer
    more = True
    while more:  # long answers flow onto further pages
        device = writer.begin_page(page)
        more, _ = story.place(frame)
        story.draw(device)
        writer.end_page()
    writer.close()
    return _brand_pdf(buffer.getvalue())


def _rgb(colour):
    return tuple(int(colour[i:i + 2], 16) / 255 for i in (1, 3, 5))


def _brand_pdf(data):
    """Logo header, red-blue-purple rule and footer on every page."""
    import pymupdf

    grey = (0.40, 0.42, 0.50)
    with pymupdf.open(stream=data, filetype="pdf") as doc:
        for number, page in enumerate(doc, 1):
            width, height = page.rect.width, page.rect.height
            if logo_path("police"):
                page.insert_image(pymupdf.Rect(50, 28, 106, 84), filename=str(logo_path("police")))
            if logo_path("arcana"):
                w = 118
                h = w / aspect("arcana")
                page.insert_image(pymupdf.Rect(width - 50 - w, 56 - h / 2, width - 50, 56 + h / 2),
                                  filename=str(logo_path("arcana")))
            page.insert_text((118, 54), TITLE, fontname="hebo", fontsize=13, color=_rgb(NAVY))
            page.insert_text((118, 70), POLICE_NAME, fontname="helv", fontsize=9.5, color=grey)
            third = (width - 100) / 3
            for i, colour in enumerate((RED, NAVY, PURPLE)):
                page.draw_rect(pymupdf.Rect(50 + i * third, 94, 50 + (i + 1) * third, 97), color=None, fill=_rgb(colour))
            page.draw_line((50, height - 44), (width - 50, height - 44), color=(0.85, 0.86, 0.90), width=0.8)
            page.insert_text((50, height - 30), f"Powered by {COMPANY_NAME}", fontname="helv", fontsize=8.5, color=grey)
            label = f"Page {number} of {doc.page_count}"
            page.insert_text((width - 50 - pymupdf.get_text_length(label, "helv", 8.5), height - 30), label,
                             fontname="helv", fontsize=8.5, color=grey)
        return doc.tobytes(garbage=3, deflate=True)


# ---- Word -------------------------------------------------------------------------------------------------------

def _add_runs(paragraph, text):
    for part, bold, italic in inline_runs(text):
        run = paragraph.add_run(part)
        run.bold, run.italic = bold, italic


def _brand_docx(doc):
    """Both logos in the page header (repeated on every page) and a footer line."""
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.shared import Inches, Pt, RGBColor

    section = doc.sections[0]
    section.top_margin, section.header_distance = Inches(1.35), Inches(0.35)
    width = section.page_width - section.left_margin - section.right_margin
    header = section.header
    table = header.add_table(rows=1, cols=2, width=width)
    left, right = table.rows[0].cells
    line = left.paragraphs[0]
    if logo_path("police"):
        line.add_run().add_picture(str(logo_path("police")), height=Inches(0.7))
    name = line.add_run(f"   {POLICE_NAME}")
    name.bold, name.font.size, name.font.color.rgb = True, Pt(13), RGBColor.from_string(NAVY[1:])
    other = right.paragraphs[0]
    other.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    if logo_path("arcana"):
        other.add_run().add_picture(str(logo_path("arcana")), width=Inches(1.55))
    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = footer.add_run(f"{POLICE_NAME}  ·  Powered by {COMPANY_NAME}")
    run.font.size, run.font.color.rgb = Pt(8.5), RGBColor(0x66, 0x6A, 0x80)


def to_docx(turn):
    from docx import Document
    from docx.shared import Pt

    d = _details(turn)
    doc = Document()
    doc.styles["Normal"].font.size = Pt(11)
    _brand_docx(doc)
    doc.add_heading(TITLE, level=1)
    doc.add_paragraph(f"{d['asked_at']} · model: {d['model']}")
    doc.add_heading("Question", level=2)
    doc.add_paragraph(d["question"])
    doc.add_heading("Answer", level=2)
    for kind, content, level in parse_blocks(d["answer"]):
        if kind == "table":
            columns = max(len(row) for row in content)
            table = doc.add_table(rows=len(content), cols=columns)
            table.style = "Table Grid"
            for r, row in enumerate(content):
                for c, cell in enumerate(row):
                    table.cell(r, c).text = plain(cell)
        elif kind == "heading":
            doc.add_heading(plain(content), level=3)
        elif kind == "bullet":
            _add_runs(doc.add_paragraph(style=["List Bullet", "List Bullet 2", "List Bullet 3"][level]), content)
        else:
            paragraph = doc.add_paragraph()
            if kind == "number":
                paragraph.paragraph_format.left_indent = Pt(18 * (level + 1))
            _add_runs(paragraph, content)
    if d["warning"]:
        doc.add_paragraph().add_run(f"Warning: {d['warning']}").bold = True
    doc.add_heading("Sources", level=2)
    for source in d["sources"]:
        doc.add_paragraph(_source_text(source))
    if not d["sources"]:
        doc.add_paragraph("No sources cited.")
    doc.add_paragraph().add_run(DISCLAIMER).italic = True
    buffer = io.BytesIO()
    doc.save(buffer)
    return buffer.getvalue()


# ---- Excel ------------------------------------------------------------------------------------------------------

XLSX_FIRST_ROW = 4  # rows 1-2 hold the logos and the title


def _brand_sheet(sheet):
    from openpyxl.drawing.image import Image as SheetImage
    from openpyxl.styles import Font

    sheet.row_dimensions[1].height = 58
    for name, anchor, height in (("police", "A1", 72), ("arcana", "B1", 58)):
        if logo_path(name):
            image = SheetImage(str(logo_path(name)))
            image.width, image.height = int(height * aspect(name)), height
            sheet.add_image(image, anchor)
    cell = sheet.cell(row=2, column=1, value=f"{TITLE}  |  {POLICE_NAME}  |  Powered by {COMPANY_NAME}")
    cell.font = Font(bold=True, size=12, color=NAVY[1:])


def to_xlsx(turn):
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill

    d = _details(turn)
    book = Workbook()
    answer = book.active
    answer.title = "Answer"
    sources = book.create_sheet("Sources")
    wrap = Alignment(wrap_text=True, vertical="top")

    def put(sheet, row, column, value, bold=False):
        cell = sheet.cell(row=row, column=column, value=clean(value)[:32000])
        cell.data_type = "s"  # always text: a line starting with "=" must never run as a formula
        cell.alignment = wrap
        if bold:
            cell.font = Font(bold=True)
        return cell

    rows = [("Question", d["question"]), ("Date", d["asked_at"]), ("Model", d["model"])]
    if d["warning"]:
        rows.append(("Warning", d["warning"]))
    lines = plain_lines(d["answer"]) or [""]
    rows += [("Answer" if i == 0 else "", line) for i, line in enumerate(lines)]
    rows.append(("Note", DISCLAIMER))
    _brand_sheet(answer)
    _brand_sheet(sources)
    for r, (name, value) in enumerate(rows, XLSX_FIRST_ROW):
        put(answer, r, 1, name, bold=True)
        put(answer, r, 2, value)
        answer.row_dimensions[r].height = 15 * max(1, len(value) // 95 + 1)  # Excel does not size wrapped rows itself
    answer.column_dimensions["A"].width = 12
    answer.column_dimensions["B"].width = 100

    for c, name in enumerate(["Label", "Document", "Pages", "Section"], 1):
        head = put(sources, XLSX_FIRST_ROW, c, name, bold=True)
        head.fill = PatternFill("solid", fgColor="E9E2FF")
    for r, s in enumerate(d["sources"], XLSX_FIRST_ROW + 1):
        for c, value in enumerate([s["label"], s["document"], s["pages"], s.get("section", "")], 1):
            put(sources, r, c, value)
    for column, width in zip("ABCD", (12, 80, 12, 50)):
        sources.column_dimensions[column].width = width
    buffer = io.BytesIO()
    book.save(buffer)
    return buffer.getvalue()


# ---- CSV --------------------------------------------------------------------------------------------------------

def _csv_safe(value):
    """Spreadsheet programs run cells that start with these characters as formulas; make them plain text."""
    value = clean(value)
    return "'" + value if value.startswith(("=", "+", "-", "@", "\t", "\r")) else value


def to_csv(turn):
    d = _details(turn)
    buffer = io.StringIO(newline="")
    out = csv.writer(buffer)
    # CSV is plain text and cannot hold pictures, so the branding is carried as two named columns instead of logos.
    out.writerow(["question", "answer", "sources", "model", "warning", "date", "department", "powered_by"])
    out.writerow([_csv_safe(v) for v in (
        d["question"], "\n".join(plain_lines(d["answer"])), "; ".join(_source_text(s) for s in d["sources"]),
        d["model"], d["warning"], d["asked_at"], POLICE_NAME, COMPANY_NAME)])
    return buffer.getvalue().encode("utf-8-sig")  # the BOM makes Excel read non-English text correctly


# ---- used by the app --------------------------------------------------------------------------------------------

FORMATS = {  # button label: (extension, MIME type, function)
    "PDF": ("pdf", "application/pdf", to_pdf),
    "Word": ("docx", "application/vnd.openxmlformats-officedocument.wordprocessingml.document", to_docx),
    "Excel": ("xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", to_xlsx),
    "CSV": ("csv", "text/csv", to_csv),
}


def file_name(turn, extension):
    slug = re.sub(r"[^A-Za-z0-9]+", "-", str(turn.get("question", ""))).strip("-")[:50] or "answer"
    stamp = re.sub(r"\D", "", str(turn.get("asked_at", "")))
    return f"{slug}{'-' + stamp if stamp else ''}.{extension}"
