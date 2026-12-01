# Police & Law RAG (Docling + Gemini + ChromaDB)

PDFs → gateway (layout + classification) → chunking router → `gemini-embedding-001` → ChromaDB → retrieval →
Gemini Flash → answer with document and page citations.

## Architecture

| Stage | Module | Choice and reason |
|---|---|---|
| Page analysis | `gateway/layout_analyzer.py` | PyMuPDF is fast and decides per page whether OCR is needed |
| Extraction | `gateway/pdf_extractor.py` | Docling for layout and tables, RapidOCR for scanned pages, PyMuPDF text as fallback |
| Classification | `gateway/document_classifier.py` | Rules only (no LLM calls), at element, page and document level |
| Chunking | `chunking/` | Router picks recursive, structural or table chunking per element run |
| Embedding | `embeddings/` | Batched, throttled, retried, L2-normalised, cached in SQLite |
| Storage | `vector_db/` | Persistent Chroma plus a document registry for incremental ingestion |
| Retrieval | `retrieval/` | Dense search, plus literal section-number and table passes |
| Answers | `generation/` | Grounded prompt, citations mapped to pages, model fallback |

## Install

Needs Python 3.11 (Windows PowerShell shown). No GPU required.

```powershell
cd RAG_PROJECT
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

The first extraction downloads Docling and OCR models (internet needed once).

## Configure the Gemini key

1. Create a key at <https://aistudio.google.com/apikey>.
2. `copy .env.example .env` and set `GEMINI_API_KEY=...`.

`.env` is git-ignored. Never put the key in code. All other settings (chunk size, overlap, top-k, models,
rate limits) are listed in `.env.example`.

**Privacy:** ingestion sends all chunk text to Google, and questions send retrieved passages. Check that this is
acceptable for your documents, and check Google's current Gemini API terms on data use, especially for the free tier.

## Run

```powershell
.venv\Scripts\python main.py sample              # copy the 20 sample PDFs into documents\input
.venv\Scripts\python main.py analyze             # extract, classify, chunk (no API calls)
.venv\Scripts\python main.py ingest              # embed and store (new or changed files only)
.venv\Scripts\python main.py status
.venv\Scripts\python main.py query "punishment for theft under section 379"     # retrieval only
.venv\Scripts\python main.py ask "What is the punishment for theft under section 379?"
.venv\Scripts\python main.py ask "..." --doc "Police Order, 2002.pdf" --type table
.venv\Scripts\streamlit run app.py               # web interface
```

`analyze` writes `extracted_data/gateway_report.json` (classification and warnings per document) and
`extracted_data/chunks_preview.jsonl` (every chunk). Read them after adding new kinds of PDF.

## Persistence and incremental ingestion

- Vectors, registry and embedding cache live in `chroma_db/`. Back it up or delete it to start over.
- Unchanged files are skipped. A changed file has its old chunks replaced. Identical copies are stored once.
- `ingest --prune` removes documents whose file was deleted.
- A failed file is recorded, the run continues, and it is retried next time.
- If the daily quota runs out, ingestion stops cleanly. Run it again later; cached embeddings are not redone.
- Changing chunk settings re-chunks on the next ingest. Changing the embedding model or size needs a new
  `COLLECTION` or `DB_DIR`.

## Scaling to all 249 PDFs

No code change is needed:

```powershell
$env:INPUT_DIR = "E:\path\to\pdfs"
.venv\Scripts\python main.py analyze
.venv\Scripts\python main.py ingest
```

Plan for it:
- **Time:** the corpus is about 10,300 pages (about 1,500 scanned). CPU extraction will take many hours.
  Run it in stages with `--limit`; finished work is cached.
- **Quota:** expect well over 10,000 chunks. Free-tier daily embedding limits will not cover that in one day;
  a paid tier is advisable. Check your limits in AI Studio and set `EMBED_RPM` / `EMBED_TPM`.
- **Memory and disk:** `PAGE_BATCH` limits pages processed at once.

## Testing and evaluation

```powershell
.venv\Scripts\python -m pytest -q                                   # offline, no key
.venv\Scripts\python -m evaluation.evaluate_retrieval               # extraction, classification, chunks
.venv\Scripts\python -m evaluation.evaluate_retrieval --online      # plus retrieval and answers (uses quota)
```

- Unit tests replace Gemini with stand-ins, so they test plumbing, not model quality.
- "Extraction recall" compares output words with the PDF text layer. It is not an accuracy measure for scans.
- Classification labels in `evaluation/expected_labels.json` were assigned by hand and are few.
- Sample questions (paragraph, table, section, multi-document, absent) are in `evaluation/queries.json`.
- Automatic grounding checks are screens only. Read the answers in `evaluation/report.json`.

## Known limitations

- **Urdu:** scanned Urdu is not OCRed. Urdu text layers are excluded by default because they were found to
  return wrong digits (a page showing 500 metres extracts as 511). `INDEX_URDU_TEXT=true` includes them.
- **Handwriting and stamps** on scanned notifications OCR poorly. OCR chunks are flagged in metadata.
- **Digits in OCR text** can be wrong. Check figures against the cited page.
- **Charts and photos** are not interpreted.
- **Complex tables** (merged or multi-level headers, multi-page continuations with new headers) may be mangled.
- **Side-margin headings** (for example the Balochistan Police Act) are interleaved with the body text, so
  section metadata is missing there.
- **Amendments** are separate documents; the system does not apply them to the base law.
- This is a search aid, not legal advice.
