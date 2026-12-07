"""The exported files are opened again with the matching libraries and their content is checked."""
import csv
import io

import pymupdf
import pytest
from docx import Document
from openpyxl import load_workbook

from export.exporters import FORMATS, file_name, parse_blocks, to_csv, to_docx, to_pdf, to_xlsx

TURN = {
    "question": "What is the punishment for theft under section 379?",
    "answer": ("## Punishment\nUnder **section 379** the punishment is [A]:\n\n- imprisonment up to *three years*\n"
               "  - of either description\n1. or fine\n\n| Offence | Term |\n|---|---|\n| Theft | 3 years |\n"
               "=HYPERLINK(\"x\") <script>alert(1)</script>\x07"),
    "sources": [{"label": "A", "document": "Pakistan Penal Code.pdf", "pages": "137-138", "section": "Of Theft"}],
    "model": "mistral.test",
    "warning": "Answer cites sources that do not exist: F",
    "asked_at": "2026-12-07 10:30",
}


def test_markdown_is_understood():
    kinds = [k for k, _, _ in parse_blocks(TURN["answer"])]
    assert kinds == ["heading", "paragraph", "bullet", "bullet", "number", "table", "paragraph"]


def test_pdf_has_question_answer_sources_and_warning():
    with pymupdf.open(stream=to_pdf(TURN), filetype="pdf") as doc:
        text = " ".join(" ".join(p.get_text() for p in doc).split())
    for expected in ("section 379", "three years", "Pakistan Penal Code.pdf", "137-138", "do not exist", "Theft", "<script>"):
        assert expected in text
    assert "**" not in text


def test_long_answer_runs_onto_more_pages():
    long = dict(TURN, answer="\n\n".join(f"Paragraph {i} " + "word " * 40 for i in range(80)))
    with pymupdf.open(stream=to_pdf(long), filetype="pdf") as doc:
        assert doc.page_count > 1 and "Paragraph 79" in " ".join(p.get_text() for p in doc)


def test_word_keeps_formatting_and_tables():
    doc = Document(io.BytesIO(to_docx(TURN)))
    text = "\n".join(p.text for p in doc.paragraphs)
    assert "section 379" in text and "Pakistan Penal Code.pdf" in text and "Warning:" in text and "**" not in text
    assert any(r.bold and r.text == "section 379" for p in doc.paragraphs for r in p.runs)
    assert doc.tables[0].cell(1, 1).text == "3 years"


def test_excel_has_two_sheets_and_no_formulas():
    book = load_workbook(io.BytesIO(to_xlsx(TURN)))
    assert book.sheetnames == ["Answer", "Sources"]
    cells = [c for sheet in book for row in sheet.iter_rows() for c in row if c.value is not None]
    assert all(c.data_type != "f" for c in cells)
    assert book["Sources"]["B5"].value == "Pakistan Penal Code.pdf" and book["Sources"]["C5"].value == "137-138"
    assert any("imprisonment up to three years" in str(c.value) for c in cells)


def test_csv_is_one_record_and_formula_safe():
    data = to_csv(dict(TURN, question="=1+1"))
    rows = list(csv.reader(io.StringIO(data.decode("utf-8-sig"), newline="")))
    assert rows[0] == ["question", "answer", "sources", "model", "warning", "date", "department", "powered_by"] and len(rows) == 2
    assert rows[1][-2:] == ["Punjab Police", "Arcana Info"]
    assert rows[1][0] == "'=1+1" and "[A] Pakistan Penal Code.pdf (page 137-138)" in rows[1][2]


@pytest.mark.parametrize("name", list(FORMATS))
def test_every_format_copes_with_no_sources_and_non_english_text(name):
    turn = {"question": "پولیس کیا ہے؟", "answer": "The answer is not available in the retrieved documents.", "sources": []}
    assert FORMATS[name][2](turn)


def test_file_names_are_safe():
    assert file_name(TURN, "pdf") == "What-is-the-punishment-for-theft-under-section-379-202612071030.pdf"
    assert file_name({"question": "../..\\??"}, "csv") == "answer.csv"


def test_both_logos_are_in_pdf_word_and_excel():
    import zipfile

    long = dict(TURN, answer="\n\n".join(f"Paragraph {i} " + "word " * 40 for i in range(80)))
    with pymupdf.open(stream=to_pdf(long), filetype="pdf") as doc:
        for page in doc:  # every page, not only the first
            assert len(page.get_images()) == 2
            assert "Powered by Arcana Info" in page.get_text() and "Punjab Police" in page.get_text()
    word = Document(io.BytesIO(to_docx(TURN)))
    assert sum(r.reltype.endswith("/image") for r in word.sections[0].header.part.rels.values()) == 2
    names = zipfile.ZipFile(io.BytesIO(to_xlsx(TURN))).namelist()
    assert len([n for n in names if n.startswith("xl/media/")]) == 4  # two logos on each of the two sheets
    assert "not an official Punjab Police record" in "\n".join(p.text for p in word.paragraphs)


def test_missing_logo_files_do_not_break_exports(monkeypatch, tmp_path):
    import export.branding as branding

    monkeypatch.setattr(branding, "ASSETS", tmp_path)
    for _, _, build in FORMATS.values():
        assert build(TURN)
    assert "<img" not in branding.header_html()