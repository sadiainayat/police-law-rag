"""Tests for scripts/count_pages.py."""
import csv
import importlib.util
from pathlib import Path

import pymupdf
import pytest

spec = importlib.util.spec_from_file_location("count_pages", Path(__file__).resolve().parent.parent / "scripts" / "count_pages.py")
count_pages = importlib.util.module_from_spec(spec)
spec.loader.exec_module(count_pages)


def make_pdf(path, pages, password=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open()
    for i in range(pages):
        doc.new_page().insert_text((72, 72), f"page {i + 1}")
    if password:
        doc.save(path, encryption=pymupdf.PDF_ENCRYPT_AES_256, owner_pw=password, user_pw=password)
    else:
        doc.save(path)
    doc.close()


def test_counts_every_pdf_including_subfolders_and_totals(tmp_path, capsys):
    make_pdf(tmp_path / "a.pdf", 3)
    make_pdf(tmp_path / "sub" / "B.PDF", 5)  # upper-case extension and a subfolder
    (tmp_path / "notes.txt").write_text("not a pdf")
    assert count_pages.main(["--dir", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "Documents: 2" in out and "Total pages: 8" in out and "notes.txt" not in out
    assert "sub/B.PDF" in out


def test_bad_files_are_listed_and_do_not_stop_the_run(tmp_path, capsys):
    make_pdf(tmp_path / "good.pdf", 4)
    (tmp_path / "broken.pdf").write_bytes(b"%PDF-1.4 this is not a real pdf")
    make_pdf(tmp_path / "locked.pdf", 2, password="secret")
    assert count_pages.main(["--dir", str(tmp_path)]) == 1  # non-zero: something could not be counted
    out = capsys.readouterr().out
    assert "Total pages: 4" in out and "2 file(s) could not be counted" in out
    assert "locked.pdf: password protected" in out and "broken.pdf: cannot open" in out


def test_csv_output(tmp_path):
    make_pdf(tmp_path / "docs" / "one.pdf", 2)
    make_pdf(tmp_path / "docs" / "two.pdf", 7)
    target = tmp_path / "pages.csv"
    assert count_pages.main(["--dir", str(tmp_path / "docs"), "--csv", str(target)]) == 0
    with open(target, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f))
    assert rows == [["document", "pages", "problem"], ["one.pdf", "2", ""], ["two.pdf", "7", ""]]


def test_empty_and_missing_folders(tmp_path, capsys):
    assert count_pages.main(["--dir", str(tmp_path)]) == 0 and "No PDF files found" in capsys.readouterr().out
    assert count_pages.main(["--dir", str(tmp_path / "nope")]) == 2 and "Folder not found" in capsys.readouterr().err
