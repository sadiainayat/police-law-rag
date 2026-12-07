"""Count the pages of every PDF in a folder.

    python scripts/count_pages.py                    # every PDF in documents/input (or INPUT_DIR from .env)
    python scripts/count_pages.py --dir "D:\\pdfs"    # another folder
    python scripts/count_pages.py --csv pages.csv    # also save the table as a CSV file (opens in Excel)

It only reads the PDF files: no API key, no internet, no database. A file that cannot be read (damaged,
password protected) is listed with the reason instead of stopping the run, and the exit code is then 1.
"""
import argparse
import csv
import sys
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def count_pages(path):
    """(page count, None) or (None, reason)."""
    try:
        with pymupdf.open(path) as doc:
            if doc.needs_pass:
                return None, "password protected"
            return doc.page_count, None
    except Exception as exc:
        return None, f"cannot open ({str(exc).splitlines()[0][:80] if str(exc) else type(exc).__name__})"


def find_pdfs(folder):
    return sorted((p for p in Path(folder).rglob("*") if p.is_file() and p.suffix.lower() == ".pdf"),
                  key=lambda p: p.relative_to(folder).as_posix().lower())


def main(argv=None):
    parser = argparse.ArgumentParser(description="Count the pages of every PDF in a folder.")
    parser.add_argument("--dir", help="folder to scan (default: documents/input, or INPUT_DIR from .env)")
    parser.add_argument("--csv", metavar="FILE", help="also save the table to this CSV file")
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")  # Windows consoles cannot print some file names

    if args.dir:
        folder = Path(args.dir)
    else:
        from config.settings import get_settings

        folder = get_settings().input_dir
    if not folder.is_dir():
        print(f"Folder not found: {folder}", file=sys.stderr)
        return 2
    files = find_pdfs(folder)
    if not files:
        print(f"No PDF files found in {folder}")
        return 0

    rows = [(p.relative_to(folder).as_posix(), *count_pages(p)) for p in files]
    width = len(str(len(rows)))
    print(f"\nFolder: {folder}\n")
    print(f"{'#':>{width}}  {'Pages':>5}  Document")
    print(f"{'-' * width}  {'-' * 5}  {'-' * 60}")
    for i, (name, pages, error) in enumerate(rows, 1):
        print(f"{i:>{width}}  {pages if pages is not None else '  -':>5}  {name}" + (f"   [{error}]" if error else ""))
    readable = [pages for _, pages, _ in rows if pages is not None]
    failed = [(name, error) for name, pages, error in rows if pages is None]
    print(f"\nDocuments: {len(rows)}   Total pages: {sum(readable):,}"
          + (f"   Largest: {max(readable)}   Smallest: {min(readable)}" if readable else ""))
    if failed:
        print(f"\n{len(failed)} file(s) could not be counted:")
        for name, error in failed:
            print(f"  {name}: {error}")

    if args.csv:
        with open(args.csv, "w", newline="", encoding="utf-8-sig") as f:  # utf-8-sig so Excel shows names correctly
            out = csv.writer(f)
            out.writerow(["document", "pages", "problem"])
            out.writerows([(name, "" if pages is None else pages, error or "") for name, pages, error in rows])
        print(f"\nSaved: {Path(args.csv).resolve()}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
