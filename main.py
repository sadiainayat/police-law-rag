"""Command line entry point. Run `python main.py -h`."""
import argparse
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

from chunking.chunking_router import route_and_chunk
from config.settings import ROOT, get_settings, setup_logging

# 20 documents chosen to cover every layout seen in the corpus (paths relative to the source folder).
SAMPLE = [
    "01_*/Pakistan Penal Code*.pdf",                 # statute, numbered sections, contents pages
    "01_*/Police Order, 2002.pdf",
    "01_*/Prevention of Electronic Crimes Act*.pdf",
    "01_*/Qanun-e-Shahadat*.pdf",
    "02_*/LRR 107 *.pdf",                            # scanned report with a table
    "02_*/LRR 135 *.pdf",                            # born-digital report with tables
    "03_*/AMENDMENTS IN THE POLICE RULES, 1934.pdf",  # scanned gazette
    "05_*/The Khyber Pakhtunkhwa Police Act, 2017.pdf",
    "06_*/Balochistan Police Act 2011*.pdf",
    "06_*/Balochistan police Dept (Information Technology Carde)*.pdf",  # scanned service rules
    "07_*/Standing Order No. 02 2024*.pdf",          # scanned standing order
    "10_*/Hotel Information Form*.pdf",              # key-value form
    "10_*/Amendments in Police Rules 1934.pdf",      # tables
    "10_*/Explosives Regulations 2026. Urdu.pdf",    # Urdu
    "13_*/Career planning of officers*.pdf",         # hybrid report
    "14_*/Social_Indicators_of_Pakistan_2016.pdf",   # statistics, many tables
    "15_*/PPC 302 Appeal - 2026LHC8859.pdf",         # judgments
    "15_*/PPC 489-F Bail - 2025LHC2901.pdf",
    "16_*/Criminal Appeal-27-2026.pdf",
    "19_*/Cr.Appeal_1038-P_2025*.pdf",
]


def cmd_sample(settings, args):
    source = Path(args.source).resolve()
    settings.input_dir.mkdir(parents=True, exist_ok=True)
    missing = []
    for pattern in SAMPLE:
        found = sorted(source.glob(pattern))
        if not found:
            missing.append(pattern)
            continue
        target = settings.input_dir / found[0].parent.name / found[0].name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(found[0], target)
    print(f"Copied {len(SAMPLE) - len(missing)} PDFs to {settings.input_dir}")
    if missing:
        print("Not found:", *missing, sep="\n  ")


def cmd_analyze(settings, args):
    """Gateway + chunking only: no API key and no API calls."""
    from gateway.pdf_extractor import extract_document
    from pipeline import discover, doc_id_for

    report, chunk_file = {}, settings.extracted_dir / "chunks_preview.jsonl"
    settings.extracted_dir.mkdir(parents=True, exist_ok=True)
    files = discover(settings.input_dir)[: args.limit]
    with open(chunk_file, "w", encoding="utf-8") as out:
        for i, path in enumerate(files, 1):
            doc_id = doc_id_for(path, settings.input_dir)
            try:
                data = extract_document(path, settings, use_cache=not args.fresh)
                chunks = route_and_chunk(data, doc_id, settings)
            except Exception as exc:
                report[doc_id] = {"error": str(exc)}
                print(f"[{i}/{len(files)}] FAILED {doc_id}: {exc}", flush=True)
                continue
            for chunk in chunks:
                out.write(json.dumps(chunk, ensure_ascii=False) + "\n")
            info = data["classification"]
            report[doc_id] = {**info, "elements": len(data["elements"]), "chunks": len(chunks),
                              "chunk_types": Counter(c["metadata"]["content_type"] for c in chunks),
                              "warnings": data["warnings"]}
            print(f"[{i}/{len(files)}] {doc_id}: pages={info['page_count']} scanned={info['scanned_pages']} "
                  f"elements={len(data['elements'])} chunks={len(chunks)} labels={info['labels']} "
                  f"warnings={len(data['warnings'])}", flush=True)
    target = settings.extracted_dir / "gateway_report.json"
    target.write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\nClassification report: {target}\nChunks preview: {chunk_file}")


def cmd_ingest(settings, args):
    from pipeline import RAGPipeline, discover

    pipe = RAGPipeline(settings)
    if args.prune:
        print("Pruned:", pipe.prune())
    files = discover(settings.input_dir)[: args.limit]
    report = pipe.ingest(files, progress=lambda i, n, d: print(f"[{i}/{n}] {d}", flush=True))
    print(json.dumps({k: len(v) for k, v in report.items()}))
    for key in ("failed", "pending"):
        if report[key]:
            print(key, *report[key], sep="\n  ")
    print("Chunks in collection:", pipe.store.count())
    return 1 if report["failed"] or report["pending"] else 0


def print_trace(trace):
    """What each retrieval stage did, in the order of the pipeline."""
    print("\n--- retrieval trace ---")
    print(f"retriever       : {trace.get('retriever')}")
    if trace.get("retriever") == "advanced":
        print(f"query type      : {trace['query_type']}")
        for q in trace["queries"]:
            print(f"  searched      : {q}")
        print(f"candidates      : vector {trace['vector_candidates']}, keyword {trace['keyword_candidates']}, "
              f"merged {trace['merged']}")
        print(f"reranker        : {trace.get('reranker') or 'NOT USED'}")
        print(f"seconds         : {trace['timings']}")
        for i, h in enumerate(trace["final"], 1):
            print(f"  [{i}] {h['score']:.3f} {h['doc'][:55]} p.{h['pages']} "
                  f"(found by {', '.join(f'{k}#{v}' for k, v in h['found_by'].items())}; "
                  f"{h['parent_chunks']} chunk(s) of context)")
    for w in trace.get("warnings", []):
        print("  WARNING:", w)


def cmd_query(settings, args):
    from pipeline import RAGPipeline

    hits, trace = RAGPipeline(settings).retriever.retrieve_with_trace(args.question, args.top_k, args.doc, args.type)
    for h in hits:
        m = h["metadata"]
        print(f"\n{h['score']:.3f} | {m['doc_name']} p.{m['pages']} | {m['content_type']} | {m['section']}")
        print(h["text"][:600])
    if args.trace:
        print_trace(trace)


def cmd_ask(settings, args):
    from pipeline import RAGPipeline

    result = RAGPipeline(settings).ask(args.question, args.top_k, args.doc, args.type)
    print("\n" + result["answer"])
    if result["sources"]:
        print("\nSources:")
        for s in result["sources"]:
            print(f"  [{s['label']}] {s['document']}, page {s['pages']}")
    print("Model:", result.get("model", "none (nothing retrieved)"))
    if result.get("warning"):
        print("WARNING:", result["warning"])
    if args.trace:
        print_trace(result["trace"])


def cmd_status(settings, args):
    from vector_db.chroma_store import ChromaStore

    store = ChromaStore(settings)
    records = store.records()
    print(f"{len(records)} documents tracked, {store.count()} chunks stored")
    for doc_id, r in records.items():
        print(f"  {r['status']:<9} pages={r['pages']:<4} chunks={r['chunks']:<5} {doc_id}")
        if r["status"] != "ingested":
            print("      ", r["detail"][:200])


def main():
    parser = argparse.ArgumentParser(description="Intelligent RAG pipeline (Amazon Bedrock + ChromaDB)")
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("sample", help="copy the 20 representative PDFs into the input folder")
    p.add_argument("--source", default=str(ROOT.parent / "pdfs"))
    p = sub.add_parser("analyze", help="extract, classify and chunk without calling any API")
    p.add_argument("--limit", type=int)
    p.add_argument("--fresh", action="store_true", help="ignore the extraction cache")
    p = sub.add_parser("ingest", help="embed and store new or changed documents")
    p.add_argument("--limit", type=int)
    p.add_argument("--prune", action="store_true", help="drop documents whose file was removed")
    for name in ("query", "ask"):
        p = sub.add_parser(name, help="retrieve chunks" if name == "query" else "answer a question")
        p.add_argument("question")
        p.add_argument("--top-k", type=int)
        p.add_argument("--trace", action="store_true", help="show what each retrieval stage did")
        p.add_argument("--doc", action="append", help="restrict to a file name (repeatable)")
        p.add_argument("--type", action="append",
                       choices=["section", "paragraph", "table", "key_value", "toc"])
    sub.add_parser("status", help="show ingestion state")
    args = parser.parse_args()

    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")  # Windows consoles cannot print Urdu otherwise
    setup_logging(10 if args.verbose else 20)
    try:
        return globals()[f"cmd_{args.command}"](get_settings(), args) or 0
    except RuntimeError as exc:
        print("Error:", exc, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
